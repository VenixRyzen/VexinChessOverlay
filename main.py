import os
import sys

os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass

import threading
import time
import mss
import chess
from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication

from chess_core.board_state import SyncStatus, TrackedBoardState, normalized_fen_key
from chess_core.opening_database import OpeningRecognizer
from chess_core.position_analyzer import PositionAnalyzer
from chess_core.synchronization import BoardSynchronizer
from engines.engine_manager import EngineManager
from overlay.diagnostic_window import DiagnosticWindow
from overlay.hotkeys import HotkeyBridge
from overlay.window import OverlayWindow
from utils.config import AppConfig
from utils.logger import get_logger
from vision.board_detector import MultiCandidateBoardDetector
from vision.calibration import HomographyCalibrator
from vision.piece_recognition import PieceRecognizer

LOG = get_logger("Main")
MSS_FACTORY = getattr(mss, "MSS", mss.mss)


class WorkerSignals(QObject):
    arrows_ready = pyqtSignal(list)
    hud_ready = pyqtSignal(str, str, bool)
    conf_ready = pyqtSignal(dict)
    diag_tick = pyqtSignal(object, object, object, str, str, float, float)
    analysis_ready = pyqtSignal(object)


class OverlayCoordinator:
    def __init__(self, app: QApplication):
        self.config = AppConfig.load()
        self.calibrator = HomographyCalibrator()
        self.detector = MultiCandidateBoardDetector()
        self.recognizer = PieceRecognizer(self.calibrator)

        self.state = TrackedBoardState()
        self.synchronizer = BoardSynchronizer(
            required_stable_frames=self.config.stability_frames_required,
            uncertain_timeout_sec=self.config.uncertain_timeout_sec,
        )
        self.opening_db = OpeningRecognizer()
        self.analyzer = PositionAnalyzer()
        self.engines = EngineManager()

        self.overlay = OverlayWindow(self.calibrator, self.config)
        self.diag_win = DiagnosticWindow(self.calibrator, self.config)
        self.hotkeys = HotkeyBridge(elo_step=self.config.elo_step)
        self.signals = WorkerSignals()

        self.lock = threading.RLock()
        self.running = True
        self.paused = False
        self.last_eval_key = ""
        self.corner_buffer = []
        self.corner_3d_buffer = []
        self._last_obs = None
        self._last_warped = None

        self._auto_load_profile()
        self._wire_signals()
        self.overlay.show()
        self.diag_win.show()
        self.hotkeys.start()
        LOG.info("Overlay ready! [K] Detect | [B] 2-Corner | [V] 3D | [F] Flip | [T] My Turn | [G] Fix | [D] Menu")

    def _auto_load_profile(self):
        try:
            loaded = self.calibrator.load_profile(self.config.active_profile)
            if loaded:
                with self.recognizer._lock:
                    self.recognizer.templates, self.recognizer.empty_refs = loaded
                LOG.info(f"Auto-loaded saved piece profile '{self.config.active_profile}'.")
        except Exception:
            pass

    def _wire_signals(self):
        self.signals.arrows_ready.connect(self.overlay.set_arrows)
        self.signals.hud_ready.connect(self.overlay.set_hud)
        self.signals.conf_ready.connect(self.overlay.set_confidence_map)
        self.signals.diag_tick.connect(self.diag_win.update_diagnostics)
        self.signals.analysis_ready.connect(self.diag_win.update_analysis_panel)

        self.hotkeys.mark_corner_requested.connect(self.on_mark_corner)
        self.hotkeys.calibrate_requested.connect(self.on_calibrate)
        self.hotkeys.recalculate_requested.connect(self.on_recalculate_midgame)
        self.hotkeys.flip_requested.connect(self.on_flip_side)
        self.hotkeys.elo_delta_requested.connect(self.on_elo_change)
        self.hotkeys.toggle_dual_arrows_requested.connect(self.on_toggle_dual_arrows)
        self.hotkeys.toggle_heatmap_requested.connect(self.on_toggle_heatmap)
        self.hotkeys.toggle_diagnostics_requested.connect(self.on_toggle_diagnostics)
        self.hotkeys.toggle_pause_requested.connect(self.on_toggle_pause)
        self.hotkeys.toggle_hide_requested.connect(self.overlay.toggle_hidden)

        if hasattr(self.hotkeys, "force_my_turn_requested"):
            self.hotkeys.force_my_turn_requested.connect(self.on_force_my_turn)
        if hasattr(self.hotkeys, "mark_3d_corner_requested"):
            self.hotkeys.mark_3d_corner_requested.connect(self.on_mark_3d_corner)

        self.diag_win.accept_calibration_clicked.connect(self.on_accept_calibration_preview)
        self.diag_win.flip_side_clicked.connect(self.on_flip_side)
        self.diag_win.recalculate_clicked.connect(self.on_recalculate_midgame)
        self.diag_win.refresh_lighting_clicked.connect(self.on_refresh_lighting)
        self.diag_win.pause_toggled.connect(self.set_paused)
        self.diag_win.settings_changed.connect(self.on_settings_changed)
        self.diag_win.save_profile_requested.connect(self.on_save_profile)
        self.diag_win.load_profile_requested.connect(self.on_load_profile)
        self.diag_win.manual_piece_edited.connect(self.on_manual_piece_edit)
        self.diag_win.history_step_requested.connect(self.on_history_step)

    def on_mark_corner(self, x: int, y: int):
        """Fast 2-corner box calibration: press [B] on Top-Left, then Bottom-Right."""
        self.corner_3d_buffer.clear()
        self.corner_buffer.append((x, y))
        if len(self.corner_buffer) == 1:
            msg = f"Corner 1/2 (Top-Left) at ({x},{y}) -> Hover Bottom-Right & press [B]"
            LOG.info(msg)
            self.overlay.set_hud(msg)
        else:
            p1, p2 = self.corner_buffer[0], self.corner_buffer[1]
            self.corner_buffer.clear()
            left, right = min(p1[0], p2[0]), max(p1[0], p2[0])
            top, bottom = min(p1[1], p2[1]), max(p1[1], p2[1])
            if (right - left) < 160 or (bottom - top) < 160:
                self.overlay.set_hud("Box too small! Hover Top-Left [B], then Bottom-Right [B]", is_error=True)
                return
            pts = [(left, top), (right, top), (right, bottom), (left, bottom)]
            self.calibrator.set_four_corners(pts, confidence=1.0)
            self.recognizer.invalidate_cache()
            self.overlay.sync_bbox(self.calibrator.bbox)
            self.overlay.set_hud("2-Corner Board Locked! Press [K] on a fresh starting board.")

    def on_mark_3d_corner(self, x: int, y: int):
        """4-corner perspective calibration for tilted 3D boards (e.g., Roblox): TL, TR, BR, BL."""
        self.corner_buffer.clear()
        labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
        self.corner_3d_buffer.append((x, y))
        idx = len(self.corner_3d_buffer)
        if idx < 4:
            msg = f"3D Corner {idx}/4 ({labels[idx - 1]}) at ({x},{y}) -> Hover {labels[idx]} & press [V]"
            LOG.info(msg)
            self.overlay.set_hud(msg)
        else:
            pts = list(self.corner_3d_buffer)
            self.corner_3d_buffer.clear()
            self.calibrator.set_four_corners(pts, confidence=1.0)
            self.recognizer.invalidate_cache()
            self.overlay.sync_bbox(self.calibrator.bbox)
            self.overlay.set_hud("3D 4-Corner Homography Locked! Press [K] on starting board.")

    def on_calibrate(self):
        was_vis = self.overlay.isVisible()
        self.overlay.hide()

        def _capture():
            if self.calibrator.H is None:
                cands = self.detector.detect_candidates()
                if not cands:
                    if was_vis and not self.paused:
                        self.overlay.show()
                    self.overlay.set_hud("Board not found: press [B] on Top-Left & Bottom-Right", is_error=True)
                    return
                best = cands[0]
                self.calibrator.set_four_corners(best.corners.tolist(), confidence=best.confidence)
                self.overlay.sync_bbox(self.calibrator.bbox)

            ok, msg = self.recognizer.capture_starting_templates()
            if was_vis and not self.paused:
                self.overlay.show()
            if ok:
                with self.lock:
                    self.state.reset_to_start()
                    self.synchronizer.reset()
                    self.analyzer.clear()
                    self.engines.clear_caches()
                    self.last_eval_key = ""
                warped = self.calibrator.grab_warped_board()
                obs = self.recognizer.observe_board()
                self.diag_win.board_canvas.update_view(warped, obs, self.state.board)
                self.overlay.set_hud(f"{msg} | FULL_SYNC Active!")
            else:
                self.overlay.set_hud(msg, is_error=True)

        QTimer.singleShot(60, _capture)

    def on_accept_calibration_preview(self):
        with self.lock:
            self.last_eval_key = ""
        self.overlay.set_hud("Calibration accepted & active.")

    def on_recalculate_midgame(self):
        with self.lock:
            self.recognizer.invalidate_cache()
            obs = self.recognizer.observe_board()
            if obs is None:
                self.overlay.set_hud("Cannot rebuild: press [B] x2 & [K] on starting board first", is_error=True)
                return
            self.engines.clear_caches()
            self.synchronizer.reset()
            self.state.board = self.synchronizer._reconstruct_partial_board(obs, self.calibrator.as_white)
            self.state.sync_status = SyncStatus.PARTIAL_RECON
            self.state.move_history_uci.clear()
            self.state.record_current_position()
            self.last_eval_key = ""
            LOG.info(f"Manual mid-game rebuild -> {self.state.board.fen()}")
            self.overlay.set_hud("Rebuilt mid-game board (Partial Sync) | Calculating...")

    def on_force_my_turn(self):
        """[T] Hotkey: Sets side-to-move to your side with a clean FEN stack (never desyncs Stockfish)."""
        with self.lock:
            clean = chess.Board(self.state.board.fen())
            clean.turn = chess.WHITE if self.calibrator.as_white else chess.BLACK
            if clean.is_valid():
                self.state.board = clean
                self.last_eval_key = ""
                self.engines.clear_caches()
                side = "White" if self.calibrator.as_white else "Black"
                LOG.info(f"Forced turn to {side} (clean FEN stack).")
                self.overlay.set_hud(f"Turn set to {side} | Calculating...")
            else:
                self.overlay.set_hud("Cannot flip turn here (king in check)", is_error=True)

    def on_flip_side(self):
        with self.lock:
            self.calibrator.as_white = not self.calibrator.as_white
            self.recognizer.invalidate_cache()
            self.last_eval_key = ""
            self.synchronizer.reset()
            side = "White" if self.calibrator.as_white else "Black"
            self.overlay.set_hud(f"Flipped side to {side}")

    def on_refresh_lighting(self):
        with self.lock:
            self.recognizer.refresh_background_lighting(self.state.board)
            self.last_eval_key = ""

    def on_elo_change(self, delta: int):
        self.config.elo = max(self.config.min_elo, min(self.config.max_elo, self.config.elo + delta))
        self.config.save()
        with self.lock:
            self.last_eval_key = ""
        self.overlay.set_hud(f"Target Elo: {self.config.elo}")

    def on_toggle_dual_arrows(self):
        self.config.show_two_arrows = not self.config.show_two_arrows
        self.config.save()
        with self.lock:
            self.last_eval_key = ""

    def on_toggle_heatmap(self):
        self.config.show_confidence_heatmap = not self.config.show_confidence_heatmap
        self.config.save()
        self.diag_win.chk_heatmap.setChecked(self.config.show_confidence_heatmap)
        self.overlay.update()

    def on_toggle_diagnostics(self):
        if self.diag_win.isVisible():
            self.diag_win.hide()
        else:
            self.diag_win.show()

    def on_toggle_pause(self):
        self.set_paused(not self.paused)
        self.diag_win.chk_pause.setChecked(self.paused)

    def set_paused(self, paused: bool):
        self.paused = paused
        self.overlay.set_paused(paused)
        LOG.info(f"Emergency Pause = {paused}")

    def on_settings_changed(self):
        self.overlay.apply_visual_settings()
        with self.lock:
            self.last_eval_key = ""

    def on_save_profile(self, name: str):
        self.calibrator.save_profile(name, self.recognizer.templates, self.recognizer.empty_refs)
        self.config.active_profile = name
        self.config.save()

    def on_load_profile(self, name: str):
        loaded = self.calibrator.load_profile(name)
        if loaded:
            with self.recognizer._lock:
                self.recognizer.templates, self.recognizer.empty_refs = loaded
                self.recognizer.invalidate_cache()
            with self.lock:
                self.last_eval_key = ""
            self.overlay.set_hud(f"Loaded profile '{name}'")

    def on_manual_piece_edit(self, sq: int, sym: str):
        with self.lock:
            clean = chess.Board(self.state.board.fen())
            if sym:
                clean.set_piece_at(sq, chess.Piece.from_symbol(sym))
                self.recognizer.learn_square_template(sq, sym)
            else:
                clean.remove_piece_at(sq)
            self.state.board = clean
            self.state.sync_status = SyncStatus.PARTIAL_RECON
            self.last_eval_key = ""
            self.diag_win.board_canvas.update_view(self._last_warped, self._last_obs, self.state.board)
            LOG.info(f"Position Editor set {chess.square_name(sq)} -> '{sym or 'Empty'}'")

    def on_history_step(self, delta: int):
        rec = self.analyzer.step_history(delta)
        if rec:
            self.signals.analysis_ready.emit(rec)

    def worker_loop(self):
        sct = MSS_FACTORY()
        frame_times = []
        last_diag_emit = 0.0
        last_cpu_time = time.process_time()
        last_wall_time = time.monotonic()

        try:
            while self.running:
                if self.paused:
                    time.sleep(0.15)
                    continue

                t0 = time.monotonic()
                obs = self.recognizer.observe_board(sct=sct)
                if obs is not None:
                    self._last_obs = obs
                    self.signals.conf_ready.emit(obs.confidence_map())

                    with self.lock:
                        synced = self.synchronizer.step(self.state, obs, self.calibrator.as_white)
                        if synced:
                            my_turn = (self.state.board.turn == chess.WHITE) == self.calibrator.as_white
                            nkey = normalized_fen_key(self.state.board)

                            if my_turn and nkey != self.last_eval_key and not self.state.board.is_game_over():
                                self.last_eval_key = nkey
                                board_snap = chess.Board(self.state.board.fen())
                                det_pieces = obs.to_piece_map()
                                sync_st = self.state.sync_status
                                counts_snap = dict(self.state.position_counts)
                                hist_snap = list(self.state.move_history_uci)
                                last_mv = self.state.last_move
                                self._run_analysis(board_snap, det_pieces, sync_st, counts_snap, hist_snap, last_mv)
                            elif not my_turn:
                                side = "White" if self.calibrator.as_white else "Black"
                                self.signals.arrows_ready.emit([])
                                self.signals.hud_ready.emit(
                                    f"{side} | Opponent's turn",
                                    f"{self.engines.last_status} · {self.state.sync_status.value}",
                                    False,
                                )

                now = time.monotonic()
                frame_times.append(now - t0)
                if len(frame_times) > 30:
                    frame_times.pop(0)

                if (now - last_diag_emit) >= 0.5:
                    if self.diag_win.isVisible() and self.calibrator.H is not None:
                        self._last_warped = self.calibrator.grab_warped_board(sct=sct)
                    avg_dt = sum(frame_times) / max(1, len(frame_times))
                    fps = 1.0 / max(0.001, avg_dt + (self.config.sample_interval_ms / 1000.0))
                    cpu_delta = time.process_time() - last_cpu_time
                    wall_delta = max(0.001, now - last_wall_time)
                    cpu_pct = min(100.0, (cpu_delta / wall_delta) * 100.0)
                    last_cpu_time = time.process_time()
                    last_wall_time = now
                    last_diag_emit = now

                    self.signals.diag_tick.emit(
                        self._last_obs,
                        self._last_warped,
                        self.state.board,
                        self.state.sync_status.value,
                        self.engines.last_status,
                        fps,
                        cpu_pct,
                    )

                time.sleep(self.config.sample_interval_ms / 1000.0)
        finally:
            sct.close()
            self.engines.shutdown()

    def _run_analysis(self, board_snap, det_pieces, sync_st, counts_snap, hist_snap, last_mv):
        side = "White" if self.calibrator.as_white else "Black"
        self.signals.hud_ready.emit(f"{side} | Thinking...", "", False)

        bundle = self.engines.evaluate_position(
            board=board_snap,
            detected_pieces=det_pieces,
            sync_status=sync_st,
            position_counts=counts_snap,
            elo=self.config.elo,
            cloud_depth=self.config.cloud_sf_depth,
            show_two_arrows=self.config.show_two_arrows,
        )

        if not bundle.best:
            self.signals.arrows_ready.emit([])
            self.signals.hud_ready.emit("No legal move resolved - press [G] to rebuild", "", True)
            return

        best = bundle.best
        theme = self.overlay.get_theme_colors()
        arrows = [(best.move, best.eval_label, theme["primary_arrow"])]

        if self.config.show_two_arrows and bundle.human_best and bundle.human_best.move != best.move:
            arrows.append((bundle.human_best.move, bundle.human_best.eval_label, theme["alt_arrow"]))

        opening = self.opening_db.identify(hist_snap, bundle.opening_name)
        alt_strs = [f"{board_snap.san(a.move)} ({a.eval_label}, d{a.depth})" for a in bundle.alternatives]

        rec = self.analyzer.record_analysis(
            board=board_snap,
            opening_name=opening,
            best_move=best.move,
            score_cp_pov=best.score_cp,
            eval_label=best.eval_label,
            depth=best.depth,
            source=best.source,
            alternatives=alt_strs,
            last_played_move=last_mv,
        )

        move_desc = f"{board_snap.san(best.move)} ({chess.square_name(best.move.from_square)}->{chess.square_name(best.move.to_square)})"
        primary_hud = f"{side} | {move_desc} [{best.eval_label}] ({bundle.engine_status})"
        secondary_hud = f"{rec.phase} · {opening} · {sync_st.value}"

        self.signals.arrows_ready.emit(arrows)
        self.signals.hud_ready.emit(primary_hud, secondary_hud, False)
        self.signals.analysis_ready.emit(rec)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    coordinator = OverlayCoordinator(app)
    worker = threading.Thread(target=coordinator.worker_loop, daemon=True)
    worker.start()
    sys.exit(app.exec())