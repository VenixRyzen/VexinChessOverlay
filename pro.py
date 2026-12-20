import os
import sys

# Lock 1:1 physical pixel scaling before importing PyQt6 so mss, pynput, and overlay align on all DPI settings
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

import time
import logging
from logging.handlers import RotatingFileHandler
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import cv2
import mss
import numpy as np
import chess
from maia2 import inference, model
from pynput import keyboard, mouse
from PyQt6.QtCore import Qt, QObject, pyqtSignal, QPointF, QRectF, QTimer
from PyQt6.QtGui import QPainter, QColor, QPen, QPolygonF, QFont, QBrush
from PyQt6.QtWidgets import QApplication, QWidget

# --- CONFIGURATION ---
DEFAULT_MY_ELO = 1500
ELO_STEP = 100
MIN_ELO = 600
MAX_ELO = 2400
GAME_SPEED = "rapid"            # "rapid" or "blitz"
DEFAULT_TWO_ARROWS = False      # False = 1 crystal-clear arrow; True = Best + Human Elo (toggle with M)
CLOUD_SF_DEPTH = 16             # Higher search depth for stronger tactical precision
LOG_FILE = "chess_overlay.log"

MSS_FACTORY = getattr(mss, "MSS", mss.mss)
PIECE_NAMES = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}


def setup_logger():
    logger = logging.getLogger("ChessOverlay")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    file_handler = RotatingFileHandler(LOG_FILE, maxBytes=1_500_000, backupCount=2, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


LOG = setup_logger()


class UiBridge(QObject):
    """Thread-safe signal bus connecting hotkeys and background workers to PyQt6."""
    corner_mark_requested = pyqtSignal()
    calibrate_requested = pyqtSignal()
    recalculate_game_requested = pyqtSignal()
    flip_requested = pyqtSignal()
    elo_change_requested = pyqtSignal(int)
    toggle_dual_arrows_requested = pyqtSignal()
    toggle_visibility_requested = pyqtSignal()
    arrows_updated = pyqtSignal(list)
    hud_updated = pyqtSignal(str, bool)  # (text, is_error)


def detect_board_region():
    """Auto-detects flat 2D chessboards across connected monitors."""
    best_candidate = None
    best_score = -1.0

    with MSS_FACTORY() as sct:
        for mon in sct.monitors[1:]:
            raw = np.array(sct.grab(mon))
            gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
            mon_h, mon_w = gray.shape

            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 35, 125)
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 300 or h < 300 or abs(w - h) > 10 or w > int(mon_w * 0.92):
                    continue

                roi = edges[y : y + h, x : x + w]
                grid_hits = 0.0
                for i in range(1, 8):
                    vx = int(round(i * w / 8.0))
                    hy = int(round(i * h / 8.0))
                    v_band = roi[:, max(0, vx - 1) : min(w, vx + 2)]
                    h_band = roi[max(0, hy - 1) : min(h, hy + 2), :]
                    grid_hits += (np.mean(v_band) + np.mean(h_band)) / 255.0

                score = grid_hits * np.sqrt(w * h)
                if score > best_score:
                    best_score = score
                    best_candidate = (mon["left"] + x, mon["top"] + y, w, h)

    if not best_candidate:
        LOG.warning("Auto board detection found no 2D grid. Use [B] twice to mark Top-Left & Bottom-Right corners (ideal for Roblox).")
        return None

    abs_x, abs_y, w, h = best_candidate
    snapped = int(round(((w + h) / 2.0) / 8.0)) * 8
    region = {"left": int(abs_x), "top": int(abs_y), "width": snapped, "height": snapped}
    LOG.info(f"Auto-detected board region: {region} (grid_score={best_score:.1f})")
    return region


class UniversalBoardRecognizer:
    """Supports both 2D browser boards and 3D top-down Roblox chess boards via background subtraction."""

    def __init__(self):
        self.region = None
        self.manual_region_locked = False
        self.as_white = True
        self.sq_w = 80.0
        self.sq_h = 80.0
        self.templates = {}      # symbol -> list of (edge_tmpl, gray_tmpl)
        self.empty_refs = {}     # (row, col) -> grayscale reference of empty square
        self._lock = threading.RLock()

    def set_region(self, region, manual=False):
        with self._lock:
            self.region = dict(region)
            self.manual_region_locked = manual
            self.sq_w = region["width"] / 8.0
            self.sq_h = region["height"] / 8.0
            LOG.info(f"Board region locked (manual={manual}): {self.region} | square={self.sq_w:.1f}x{self.sq_h:.1f}px")

    def grab_board(self, sct=None):
        with self._lock:
            if not self.region:
                return None
            region_copy = dict(self.region)

        if sct is not None:
            img = np.array(sct.grab(region_copy))
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

        with MSS_FACTORY() as temp_sct:
            img = np.array(temp_sct.grab(region_copy))
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

    def _crop_square(self, gray_board, row, col, margin_ratio=0.14):
        y0 = int(round(row * self.sq_h))
        y1 = int(round((row + 1) * self.sq_h))
        x0 = int(round(col * self.sq_w))
        x1 = int(round((col + 1) * self.sq_w))

        my = int(round((y1 - y0) * margin_ratio))
        mx = int(round((x1 - x0) * margin_ratio))
        return gray_board[y0 + my : y1 - my, x0 + mx : x1 - mx]

    def _to_edge_map(self, crop):
        blurred = cv2.GaussianBlur(crop, (3, 3), 0)
        return cv2.Canny(blurred, 32, 110)

    def _square_is_occupied(self, gray_board, row, col, empty_refs_snap):
        """Uses empty-square background subtraction + texture variance to ignore empty/highlighted tiles."""
        crop = self._crop_square(gray_board, row, col, 0.16)
        if crop.size == 0:
            return False

        ref = empty_refs_snap.get((row, col))
        if ref is not None and ref.shape == crop.shape:
            diff = cv2.absdiff(crop, ref)
            mean_diff = float(np.mean(diff))
            std_diff = float(np.std(diff))
            # A real piece creates strong structural contrast (std_diff > 15);
            # an empty square with a flat yellow move highlight has uniform diff (low std_diff).
            if mean_diff < 11.0 and std_diff < 13.0:
                return False
            if std_diff < 12.5 and mean_diff < 28.0:
                return False
            return True

        # Fallback edge test before empty_refs exist
        feat = self._to_edge_map(crop)
        return np.count_nonzero(feat) >= (feat.size * 0.045)

    def _classify_polarity(self, gray_board, row, col):
        """Determines White ('W') vs Black ('B') piece by comparing core brightness to outer square border."""
        sq = self._crop_square(gray_board, row, col, 0.04)
        if sq.shape[0] < 12 or sq.shape[1] < 12:
            return None

        ring_m = max(2, int(sq.shape[0] * 0.08))
        inner_m = int(sq.shape[0] * 0.24)
        mask = np.zeros(sq.shape, dtype=bool)
        mask[ring_m:-ring_m, ring_m:-ring_m] = True
        mask[inner_m:-inner_m, inner_m:-inner_m] = False
        bg_vals = sq[mask]
        if bg_vals.size == 0:
            return None
        bg_lum = float(np.median(bg_vals))

        core_m = int(sq.shape[0] * 0.35)
        core = sq[core_m:-core_m, core_m:-core_m]
        if core.size == 0:
            return None
        core_lum = float(np.median(core))

        if core_lum > bg_lum + 12.0:
            return "W"
        if core_lum < bg_lum - 12.0:
            return "B"
        return None

    def _detect_orientation(self, gray_board):
        """Compares bright highlight pixels (>180) in top 2 ranks vs bottom 2 ranks."""
        top_bright = 0
        bot_bright = 0
        for col in range(8):
            for r in (0, 1):
                c = self._crop_square(gray_board, r, col, 0.20)
                top_bright += int(np.count_nonzero(c > 180))
            for r in (6, 7):
                c = self._crop_square(gray_board, r, col, 0.20)
                bot_bright += int(np.count_nonzero(c > 180))
        return bot_bright >= top_bright

    def flip_orientation_only(self):
        with self._lock:
            self.as_white = not self.as_white
            LOG.info(f"Orientation flipped manually to: {'White' if self.as_white else 'Black'}")
            return self.as_white

    def calibrate_from_starting_position(self, forced_as_white=None):
        gray = self.grab_board()
        if gray is None:
            LOG.error("Calibration failed: board region not set.")
            return False, "No board region set"

        with self._lock:
            # Verify middle ranks (rows 2..5) are actually empty so mid-game K doesn't corrupt templates
            middle_edges = 0
            for r in range(2, 6):
                for c in range(8):
                    feat = self._to_edge_map(self._crop_square(gray, r, c, 0.22))
                    if np.count_nonzero(feat) > (feat.size * 0.08):
                        middle_edges += 1

            if self.templates and forced_as_white is None and middle_edges > 4:
                LOG.warning(f"Calibration skipped: {middle_edges} occupied middle squares detected (not a starting board). Use [G] to recalculate mid-game.")
                return False, "Not starting layout (use G mid-game)"

            self.as_white = self._detect_orientation(gray) if forced_as_white is None else forced_as_white

            # 1. Capture empty square background references from middle ranks (2..5)
            new_empty_refs = {}
            for r in range(2, 6):
                for c in range(8):
                    new_empty_refs[(r, c)] = self._crop_square(gray, r, c, 0.16).copy()

            # Map checkerboard parity to outer ranks (0, 1, 6, 7)
            for r in (0, 1, 6, 7):
                ref_r = 2 if (r % 2 == 0) else 3
                for c in range(8):
                    src = new_empty_refs[(ref_r, c)]
                    target_shape = self._crop_square(gray, r, c, 0.16).shape
                    if src.shape != target_shape and target_shape[0] > 0 and target_shape[1] > 0:
                        src = cv2.resize(src, (target_shape[1], target_shape[0]))
                    new_empty_refs[(r, c)] = src

            # 2. Capture piece templates (both edge + normalized grayscale) from starting squares
            start_board = chess.Board()
            new_templates = {}
            for sq in chess.SQUARES:
                piece = start_board.piece_at(sq)
                if not piece:
                    continue
                file_idx = chess.square_file(sq)
                rank_idx = chess.square_rank(sq)
                row = (7 - rank_idx) if self.as_white else rank_idx
                col = file_idx if self.as_white else (7 - file_idx)

                tmpl_crop = self._crop_square(gray, row, col, 0.21)
                edge_tmpl = self._to_edge_map(tmpl_crop)
                new_templates.setdefault(piece.symbol(), []).append((edge_tmpl, tmpl_crop.copy()))

            self.empty_refs = new_empty_refs
            self.templates = new_templates
            side_str = "White" if self.as_white else "Black"
            LOG.info(f"Calibration complete! Side={side_str}, Region={self.region}")
            return True, f"Calibrated ({side_str})"

    def read_piece_placement(self, sct=None):
        with self._lock:
            if not self.templates or not self.region:
                return None
            templates_snap = {k: list(v) for k, v in self.templates.items()}
            empty_refs_snap = dict(self.empty_refs)
            as_white = self.as_white

        gray = self.grab_board(sct=sct)
        if gray is None:
            return None

        detected = {}
        for row in range(8):
            for col in range(8):
                if not self._square_is_occupied(gray, row, col, empty_refs_snap):
                    continue

                search_crop = self._crop_square(gray, row, col, 0.13)
                search_edge = self._to_edge_map(search_crop)
                polarity = self._classify_polarity(gray, row, col)

                best_piece = None
                best_score = 0.34

                for symbol, tmpl_pairs in templates_snap.items():
                    if polarity == "W" and not symbol.isupper():
                        continue
                    if polarity == "B" and not symbol.islower():
                        continue

                    for edge_tmpl, gray_tmpl in tmpl_pairs:
                        if search_edge.shape[0] < edge_tmpl.shape[0] or search_edge.shape[1] < edge_tmpl.shape[1]:
                            continue
                        # Hybrid correlation: 65% structural edges + 35% grayscale shading (helps 3D Roblox pieces)
                        res_e = cv2.matchTemplate(search_edge, edge_tmpl, cv2.TM_CCOEFF_NORMED)
                        res_g = cv2.matchTemplate(search_crop, gray_tmpl, cv2.TM_CCOEFF_NORMED)
                        score = 0.65 * float(res_e.max()) + 0.35 * float(res_g.max())
                        if score > best_score:
                            best_score = score
                            best_piece = symbol

                if best_piece:
                    file_idx = col if as_white else (7 - col)
                    rank_idx = (7 - row) if as_white else row
                    sq = chess.square(file_idx, rank_idx)
                    detected[sq] = best_piece

        return detected


class CleanOverlayWindow(QWidget):
    """High-clarity click-through overlay with source piece ring, target box, and single-line HUD."""

    def __init__(self):
        super().__init__()
        self.region = {"left": 0, "top": 0, "width": 640, "height": 640}
        self.as_white = True
        self.arrows = []
        self.hud_text = f"Elo {DEFAULT_MY_ELO} | Press [K] on start board (or [B] twice for Roblox)"
        self.hud_is_error = False
        self.overlay_visible = True

        self.setGeometry(0, 0, 640, 640)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def sync_geometry(self, region, as_white):
        self.region = dict(region)
        self.as_white = as_white
        self.setGeometry(region["left"], region["top"], region["width"], region["height"])
        self.update()

    def set_arrows(self, arrows):
        self.arrows = arrows
        self.update()

    def set_hud(self, text, is_error=False):
        self.hud_text = text
        self.hud_is_error = is_error
        self.update()

    def toggle_visibility(self):
        self.overlay_visible = not self.overlay_visible
        LOG.info(f"Overlay visibility toggled: {self.overlay_visible}")
        self.update()

    def _square_rect(self, sq):
        sq_w = self.region["width"] / 8.0
        sq_h = self.region["height"] / 8.0
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        col = file_idx if self.as_white else (7 - file_idx)
        row = (7 - rank_idx) if self.as_white else rank_idx
        return QRectF(col * sq_w, row * sq_h, sq_w, sq_h)

    def _square_center(self, sq):
        r = self._square_rect(sq)
        return QPointF(r.center().x(), r.center().y())

    def paintEvent(self, event):
        if not self.overlay_visible:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Draw secondary arrow first, primary arrow on top
        for idx in range(len(self.arrows) - 1, -1, -1):
            move, label, color = self.arrows[idx]
            is_primary = (idx == 0)
            self._draw_clear_move_guide(painter, move, label, color, is_primary)

        self._draw_hud(painter)

    def _draw_hud(self, painter):
        if not self.hud_text:
            return
        font = QFont("Consolas", 10, QFont.Weight.Bold)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(self.hud_text)
        pill_rect = QRectF(8, 8, text_w + 22, 26)

        bg_color = QColor(150, 25, 25, 225) if self.hud_is_error else QColor(14, 18, 25, 215)
        border_color = QColor(255, 110, 110, 220) if self.hud_is_error else QColor(65, 195, 135, 160)

        painter.setPen(QPen(border_color, 1.5))
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(pill_rect, 6, 6)

        painter.setPen(QColor(245, 250, 255, 255))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, self.hud_text)

    def _draw_clear_move_guide(self, painter, move, label, color, is_primary):
        from_rect = self._square_rect(move.from_square)
        to_rect = self._square_rect(move.to_square)
        start = self._square_center(move.from_square)
        end = self._square_center(move.to_square)

        # 1. Source square ring (shows clearly WHICH piece to move)
        if is_primary:
            ring_margin = from_rect.width() * 0.12
            ring_rect = from_rect.adjusted(ring_margin, ring_margin, -ring_margin, -ring_margin)
            painter.setPen(QPen(color, 3.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(ring_rect)

            # 2. Target square box (shows clearly WHERE to drop it)
            box_margin = to_rect.width() * 0.08
            target_box = to_rect.adjusted(box_margin, box_margin, -box_margin, -box_margin)
            fill = QColor(color)
            fill.setAlpha(45)
            painter.setPen(QPen(color, 3.0))
            painter.setBrush(QBrush(fill))
            painter.drawRoundedRect(target_box, 6, 6)

        # 3. Clean directional shaft & arrowhead
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        dist = max(1.0, float(np.hypot(dx, dy)))
        ux, uy = dx / dist, dy / dist

        # Start slightly outside piece center and stop cleanly inside target square
        start_pt = QPointF(start.x() + ux * (from_rect.width() * 0.22), start.y() + uy * (from_rect.height() * 0.22))
        end_pt = QPointF(end.x() - ux * (to_rect.width() * 0.14), end.y() - uy * (to_rect.height() * 0.14))

        stroke_w = 10 if is_primary else 6
        painter.setPen(QPen(color, stroke_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(start_pt, end_pt)

        angle = np.arctan2(dy, dx)
        head_len = 22.0 if is_primary else 16.0
        p1 = QPointF(
            end_pt.x() - head_len * np.cos(angle - np.pi / 6),
            end_pt.y() - head_len * np.sin(angle - np.pi / 6),
        )
        p2 = QPointF(
            end_pt.x() - head_len * np.cos(angle + np.pi / 6),
            end_pt.y() - head_len * np.sin(angle + np.pi / 6),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([end_pt, p1, p2]))

        if label:
            font = QFont("Consolas", 9, QFont.Weight.Bold)
            painter.setFont(font)
            lw = painter.fontMetrics().horizontalAdvance(label)
            y_offset = -12 if is_primary else 14
            badge = QRectF(end_pt.x() - (lw + 10) / 2.0, end_pt.y() + y_offset, lw + 10, 18)
            painter.setBrush(QBrush(QColor(14, 18, 25, 220)))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setPen(QColor(255, 255, 255, 250))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)


class PrecisionChessController:
    """Fast, anti-shuffle, repetition-aware dual-engine controller with full mid-game rebuild."""

    def __init__(self, recognizer, bridge):
        self.recognizer = recognizer
        self.bridge = bridge
        self.board = chess.Board()
        self.running = True
        self.my_elo = DEFAULT_MY_ELO
        self.show_two_arrows = DEFAULT_TWO_ARROWS
        self.last_evaluated_fen = ""
        self.last_user_move = None
        self.seen_positions = {}  # board_fen() -> count
        self.desync_streak = 0
        self.lock = threading.Lock()

        self.maia_cache = {}
        self.sf_cache = {}
        self.http = requests.Session()
        self.executor = ThreadPoolExecutor(max_workers=3)

        LOG.info(f"Loading Maia-2 ({GAME_SPEED})...")
        self.maia_model = model.from_pretrained(type=GAME_SPEED, device="auto")
        self.maia_prepared = inference.prepare()
        LOG.info("Maia-2 loaded successfully.")

    def _side_name(self):
        return "White" if self.recognizer.as_white else "Black"

    def _describe_move(self, board_obj, move):
        piece = board_obj.piece_at(move.from_square)
        p_name = PIECE_NAMES.get(piece.piece_type, "Piece") if piece else "Piece"
        f_sq = chess.square_name(move.from_square)
        t_sq = chess.square_name(move.to_square)
        return f"{p_name} {f_sq} -> {t_sq}"

    def _record_position(self, board_obj):
        bfen = board_obj.board_fen()
        self.seen_positions[bfen] = self.seen_positions.get(bfen, 0) + 1

    def adjust_elo(self, delta):
        with self.lock:
            new_elo = max(MIN_ELO, min(MAX_ELO, self.my_elo + delta))
            if new_elo == self.my_elo:
                return
            self.my_elo = new_elo
            self.last_evaluated_fen = ""
            LOG.info(f"Target Elo adjusted to {self.my_elo}")
            self.bridge.hud_updated.emit(f"{self._side_name()} | Elo {self.my_elo} | Updating...", False)

    def toggle_two_arrows(self):
        with self.lock:
            self.show_two_arrows = not self.show_two_arrows
            self.last_evaluated_fen = ""
            LOG.info(f"Two-arrow mode: {self.show_two_arrows}")

    def on_side_flipped(self):
        with self.lock:
            self.last_evaluated_fen = ""
            self.desync_streak = 3
            self.bridge.arrows_updated.emit([])
            self.bridge.hud_updated.emit(f"{self._side_name()} | Elo {self.my_elo} | Perspective flipped", False)

    def reset_game_state(self):
        with self.lock:
            self.board = chess.Board()
            self.last_evaluated_fen = ""
            self.last_user_move = None
            self.seen_positions.clear()
            self._record_position(self.board)
            self.desync_streak = 0
            self.bridge.arrows_updated.emit([])
            self.bridge.hud_updated.emit(f"{self._side_name()} | Elo {self.my_elo} | Ready", False)

    def recalculate_whole_game(self):
        """[G] Hotkey: Clears caches & broken state, reads live board from screen, and recalculates best move."""
        with self.lock:
            if not self.recognizer.templates:
                LOG.error("Cannot recalculate game: piece templates not calibrated yet. Press [K] on a starting board first.")
                self.bridge.hud_updated.emit("ERROR: Press [K] on a starting board first!", True)
                return

            detected = self.recognizer.read_piece_placement()
            if not detected or len(detected) < 2:
                LOG.error(f"Recalculate failed: only {len(detected) if detected else 0} pieces readable on screen.")
                self.bridge.hud_updated.emit("ERROR: Board unreadable - press [B] twice to set corners", True)
                return

            self.maia_cache.clear()
            self.sf_cache.clear()
            self.seen_positions.clear()
            self.last_user_move = None
            self.last_evaluated_fen = ""

            # Check if screen is actually at starting position
            fresh = chess.Board()
            if self._score_board_match(fresh, detected) >= 60:
                self.board = fresh
                LOG.info("Recalculate [G]: Detected fresh starting board.")
            else:
                self.board = self._reconstruct_board_from_vision(detected)
                LOG.info(f"Recalculate [G]: Rebuilt live mid-game position -> {self.board.fen()} ({len(detected)} pieces)")

            self._record_position(self.board)
            self.desync_streak = 0
            self.bridge.arrows_updated.emit([])
            self.bridge.hud_updated.emit(f"{self._side_name()} | Recalculating whole board...", False)

    def _score_board_match(self, candidate_board, detected_map):
        matches = 0
        for sq in chess.SQUARES:
            piece = candidate_board.piece_at(sq)
            det = detected_map.get(sq)
            if (piece.symbol() if piece else None) == det:
                matches += 1
        return matches

    def _is_physically_valid_move(self, board_obj, move, detected_map):
        if move not in board_obj.legal_moves:
            return False

        if board_obj.is_castling(move):
            king_sym = "K" if board_obj.turn == chess.WHITE else "k"
            rook_sym = "R" if board_obj.turn == chess.WHITE else "r"
            if detected_map.get(move.from_square) != king_sym:
                return False
            rook_sq = chess.H1 if move.to_square == chess.G1 else (
                chess.A1 if move.to_square == chess.C1 else (
                    chess.H8 if move.to_square == chess.G8 else chess.A8
                )
            )
            if detected_map.get(rook_sq) != rook_sym:
                return False

        piece = board_obj.piece_at(move.from_square)
        if piece and piece.piece_type in (chess.ROOK, chess.BISHOP, chess.QUEEN):
            for sq in chess.SquareSet.between(move.from_square, move.to_square):
                if detected_map.get(sq) is not None:
                    return False

        return True

    def _reconstruct_board_from_vision(self, detected):
        base = chess.Board(fen=None)
        for sq, sym in detected.items():
            base.set_piece_at(sq, chess.Piece.from_symbol(sym))

        # Disable castling on mid-game reconstructions to prevent illegal 2-square King arrows
        base.set_castling_fen("-")

        preferred_turn = chess.WHITE if self.recognizer.as_white else chess.BLACK
        for turn in (preferred_turn, not preferred_turn):
            cand = base.copy()
            cand.turn = turn
            if cand.is_valid():
                return cand

        emergency = base.copy()
        emergency.turn = preferred_turn
        if not emergency.king(chess.WHITE):
            emergency.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
        if not emergency.king(chess.BLACK):
            emergency.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
        return emergency

    def _sync_board_to_detection(self, detected):
        fresh = chess.Board()
        if self._score_board_match(fresh, detected) >= 60:
            if self.board.fen() != fresh.fen():
                self.board = fresh
                self.seen_positions.clear()
                self.last_user_move = None
                self._record_position(self.board)
                LOG.info("New game detected: reset board state.")
            self.desync_streak = 0
            return True

        best_score = self._score_board_match(self.board, detected) + 0.5
        best_board = self.board
        best_user_move = None

        my_color = chess.WHITE if self.recognizer.as_white else chess.BLACK

        for m1 in list(self.board.legal_moves):
            turn1 = self.board.turn
            self.board.push(m1)
            sc1 = float(self._score_board_match(self.board, detected))
            if sc1 > best_score:
                best_score = sc1
                best_board = self.board.copy()
                if turn1 == my_color:
                    best_user_move = m1

            if sc1 < 63.0:
                for m2 in self.board.legal_moves:
                    turn2 = self.board.turn
                    self.board.push(m2)
                    sc2 = float(self._score_board_match(self.board, detected))
                    if sc2 > best_score:
                        best_score = sc2
                        best_board = self.board.copy()
                        if turn2 == my_color:
                            best_user_move = m2
                        elif turn1 == my_color:
                            best_user_move = m1
                    self.board.pop()
            self.board.pop()

        if best_score >= 58.0:
            if best_board is not self.board:
                self.board = best_board
                self._record_position(self.board)
                if best_user_move is not None:
                    self.last_user_move = best_user_move
                LOG.debug(f"Synced board (match={best_score:.0f}/64): {self.board.fen()}")
            self.desync_streak = 0
            return True

        self.desync_streak += 1
        LOG.warning(f"Board sync mismatch #{self.desync_streak} (best={best_score:.0f}/64, detected={len(detected)} pieces)")
        if self.desync_streak >= 3:
            self.board = self._reconstruct_board_from_vision(detected)
            self._record_position(self.board)
            self.desync_streak = 0
            LOG.info(f"Vision failsafe rebuilt board: {self.board.fen()}")
            return True

        return False

    def sync_and_analyze(self):
        sct = MSS_FACTORY()
        try:
            while self.running:
                try:
                    det1 = self.recognizer.read_piece_placement(sct=sct)
                    if det1 and len(det1) >= 2:
                        time.sleep(0.06)
                        det2 = self.recognizer.read_piece_placement(sct=sct)

                        shared = sum(1 for sq in chess.SQUARES if det1.get(sq) == det2.get(sq)) if det2 else 0
                        if det2 and shared >= 61:
                            with self.lock:
                                if not self._sync_board_to_detection(det2):
                                    time.sleep(0.10)
                                    continue

                                my_turn = (self.board.turn == chess.WHITE) == self.recognizer.as_white
                                fen = self.board.fen()
                                elo = self.my_elo
                                show_two = self.show_two_arrows

                                if my_turn and fen != self.last_evaluated_fen and not self.board.is_game_over():
                                    self.last_evaluated_fen = fen
                                    board_snap = self.board.copy()
                                    det_snap = dict(det2)
                                    self._evaluate_fast_and_clean(board_snap, det_snap, fen, elo, show_two)
                                elif not my_turn:
                                    self.bridge.arrows_updated.emit([])
                                    self.bridge.hud_updated.emit(f"{self._side_name()} | Elo {elo} | Opponent's turn", False)
                except Exception as exc:
                    LOG.exception(f"Loop exception recovered: {exc}")

                time.sleep(0.10)
        finally:
            sct.close()

    def _apply_anti_shuffle_scoring(self, board_snap, candidates):
        """
        candidates: list of (chess.Move, score_cp, label_str)
        Penalizes reversing the last move (e.g., Knight f3 -> g1) or repeating prior positions.
        """
        if not candidates:
            return []

        in_check = board_snap.is_check()
        scored = []
        for move, cp, lbl in candidates:
            adjusted_cp = cp

            # Check if move gives immediate checkmate
            board_snap.push(move)
            gives_mate = board_snap.is_checkmate()
            next_bfen = board_snap.board_fen()
            seen_count = self.seen_positions.get(next_bfen, 0)
            board_snap.pop()

            if gives_mate:
                adjusted_cp += 50000
            elif not in_check and not board_snap.is_capture(move):
                # 1. Penalize moving a piece right back to where it just came from
                if (
                    self.last_user_move is not None
                    and move.from_square == self.last_user_move.to_square
                    and move.to_square == self.last_user_move.from_square
                ):
                    adjusted_cp -= 130
                    LOG.debug(f"Anti-shuffle penalized backtrack move {move.uci()}")

                # 2. Penalize repeating a position already seen in this game when not losing
                if seen_count >= 1 and cp > -80:
                    adjusted_cp -= 160 * seen_count
                    LOG.debug(f"Anti-repetition penalized repeat move {move.uci()} (seen={seen_count})")

            scored.append((adjusted_cp, move, cp, lbl))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(move, cp, lbl) for _, move, cp, lbl in scored]

    def _fetch_chess_api_multipv(self, fen):
        t0 = time.perf_counter()
        resp = self.http.post(
            "https://chess-api.com/v1",
            json={"fen": fen, "depth": CLOUD_SF_DEPTH, "variants": 3},
            timeout=1.6,
        )
        data = resp.json()
        variants = data.get("variants") or [data]
        results = []
        for v in variants:
            uci = v.get("move")
            if not uci:
                continue
            mate = v.get("mate")
            ev = v.get("eval")
            if mate is not None:
                cp = 20000 - abs(int(mate)) if int(mate) > 0 else -20000 + abs(int(mate))
                lbl = f"M{mate}"
            elif ev is not None:
                cp = int(round(float(ev) * 100))
                lbl = f"{float(ev):+.2f}"
            else:
                cp = 0
                lbl = ""
            results.append((uci, cp, lbl))
        LOG.debug(f"chess-api responded in {(time.perf_counter() - t0)*1000:.0f}ms ({len(results)} lines)")
        return results or None

    def _fetch_lichess_multipv(self, fen):
        t0 = time.perf_counter()
        resp = self.http.get(
            "https://lichess.org/api/cloud-eval",
            params={"fen": fen, "multiPv": 3},
            timeout=1.4,
        )
        if resp.status_code != 200:
            return None
        pvs = resp.json().get("pvs") or []
        results = []
        for pv in pvs:
            uci = pv.get("moves", "").split(" ")[0]
            if not uci:
                continue
            mate = pv.get("mate")
            cp = pv.get("cp")
            if mate is not None:
                cp_val = 20000 - abs(int(mate)) if int(mate) > 0 else -20000 + abs(int(mate))
                lbl = f"M{mate}"
            elif cp is not None:
                cp_val = int(cp)
                lbl = f"{cp_val / 100.0:+.2f}"
            else:
                cp_val = 0
                lbl = ""
            results.append((uci, cp_val, lbl))
        LOG.debug(f"lichess cloud-eval responded in {(time.perf_counter() - t0)*1000:.0f}ms ({len(results)} lines)")
        return results or None

    def _get_engine_lines_parallel(self, board_snap, det_snap, fen):
        """Races primary & fallback Stockfish endpoints in parallel for lowest latency."""
        if fen in self.sf_cache:
            return self.sf_cache[fen]

        futures = [
            self.executor.submit(self._fetch_chess_api_multipv, fen),
            self.executor.submit(self._fetch_lichess_multipv, fen),
        ]

        raw_lines = None
        for fut in as_completed(futures, timeout=1.8):
            try:
                res = fut.result()
                if res:
                    raw_lines = res
                    break
            except Exception as exc:
                LOG.debug(f"Cloud SF worker failed: {exc}")

        if not raw_lines:
            LOG.warning("Both cloud SF endpoints timed out; falling back to local Maia-2.")
            return []

        valid = []
        for uci, cp, lbl in raw_lines:
            try:
                cand = chess.Move.from_uci(uci)
                if self._is_physically_valid_move(board_snap, cand, det_snap):
                    valid.append((cand, cp, lbl))
            except Exception:
                continue

        if valid:
            self.sf_cache[fen] = valid
        return valid

    def _get_maia_lines(self, board_snap, det_snap, fen, elo):
        key = (fen, elo)
        if key in self.maia_cache:
            return self.maia_cache[key]

        try:
            move_probs, _ = inference.inference_each(self.maia_model, self.maia_prepared, fen, elo, elo)
            ranked = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)
            valid = []
            for uci, prob in ranked:
                cand = chess.Move.from_uci(uci)
                if self._is_physically_valid_move(board_snap, cand, det_snap):
                    valid.append((cand, int(prob * 100), f"Human {prob*100:.0f}%"))
                if len(valid) == 3:
                    break
            self.maia_cache[key] = valid
            return valid
        except Exception as exc:
            LOG.error(f"Maia-2 inference error: {exc}")
            return []

    def _evaluate_fast_and_clean(self, board_snap, det_snap, fen, elo, show_two):
        t_start = time.perf_counter()
        self.bridge.hud_updated.emit(f"{self._side_name()} | Calculating...", False)

        # Run Maia-2 locally while racing cloud Stockfish endpoints
        maia_fut = self.executor.submit(self._get_maia_lines, board_snap, det_snap, fen, elo)
        sf_lines = self._get_engine_lines_parallel(board_snap, det_snap, fen)
        maia_lines = maia_fut.result()

        arrows = []
        chosen_move = None
        eval_text = ""

        if sf_lines:
            clean_sf = self._apply_anti_shuffle_scoring(board_snap, sf_lines)
            best_move, _, best_lbl = clean_sf[0]
            chosen_move = best_move
            eval_text = f" ({best_lbl})" if best_lbl else ""
            arrows.append((best_move, best_lbl, QColor(0, 225, 115, 225)))

            if show_two and maia_lines:
                clean_maia = self._apply_anti_shuffle_scoring(board_snap, maia_lines)
                if clean_maia and clean_maia[0][0] != best_move:
                    arrows.append((clean_maia[0][0], f"Elo {elo}", QColor(45, 165, 255, 200)))
        elif maia_lines:
            clean_maia = self._apply_anti_shuffle_scoring(board_snap, maia_lines)
            best_move, _, best_lbl = clean_maia[0]
            chosen_move = best_move
            eval_text = " (Offline Maia)"
            arrows.append((best_move, best_lbl, QColor(45, 165, 255, 225)))

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.bridge.arrows_updated.emit(arrows)

        if chosen_move:
            desc = self._describe_move(board_snap, chosen_move)
            LOG.info(f"Move recommended in {elapsed_ms:.0f}ms: {desc}{eval_text} | FEN={fen}")
            self.bridge.hud_updated.emit(f"{self._side_name()} | {desc}{eval_text}", False)
        else:
            LOG.error(f"No valid legal move could be resolved for FEN={fen}")
            self.bridge.hud_updated.emit("ERROR: Sync lost - press [G] to recalculate game", True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    recognizer = UniversalBoardRecognizer()
    overlay = CleanOverlayWindow()
    overlay.show()

    bridge = UiBridge()
    controller = PrecisionChessController(recognizer, bridge)

    bridge.arrows_updated.connect(overlay.set_arrows)
    bridge.hud_updated.connect(overlay.set_hud)
    bridge.toggle_visibility_requested.connect(overlay.toggle_visibility)
    bridge.elo_change_requested.connect(controller.adjust_elo)
    bridge.toggle_dual_arrows_requested.connect(controller.toggle_two_arrows)
    bridge.recalculate_game_requested.connect(controller.recalculate_whole_game)

    # 2-Corner calibration state for Roblox RoChess / custom 3D boards
    corner_points = []
    mouse_ctrl = mouse.Controller()

    def on_mark_corner():
        pos = mouse_ctrl.position
        corner_points.append((int(pos[0]), int(pos[1])))
        if len(corner_points) == 1:
            msg = f"Corner 1 set at {corner_points[0]} -> Move mouse to Bottom-Right corner & press [B]"
            LOG.info(msg)
            overlay.set_hud(msg, False)
        elif len(corner_points) >= 2:
            p1, p2 = corner_points[0], corner_points[1]
            corner_points.clear()
            left, right = min(p1[0], p2[0]), max(p1[0], p2[0])
            top, bottom = min(p1[1], p2[1]), max(p1[1], p2[1])
            w, h = right - left, bottom - top
            if w < 160 or h < 160:
                LOG.error(f"Corner box too small ({w}x{h}px). Press [B] on Top-Left and Bottom-Right corners.")
                overlay.set_hud("ERROR: Box too small - press [B] on opposite corners", True)
                return
            region = {"left": left, "top": top, "width": w, "height": h}
            recognizer.set_region(region, manual=True)
            overlay.sync_geometry(region, recognizer.as_white)
            overlay.set_hud("Corners locked! Now press [K] on the starting board.", False)

    def run_calibration(forced_side=None):
        was_visible = overlay.isVisible()
        overlay.hide()

        def _capture_and_restore():
            # Use manually locked corners if [B] was used (Roblox), otherwise auto-detect 2D board
            if recognizer.manual_region_locked and recognizer.region:
                region = recognizer.region
            else:
                region = detect_board_region()
                if not region:
                    if was_visible:
                        overlay.show()
                    overlay.set_hud("Board not auto-found: hover Top-Left & press [B], then Bottom-Right & [B]", True)
                    return
                recognizer.set_region(region, manual=False)

            ok, status_msg = recognizer.calibrate_from_starting_position(forced_as_white=forced_side)
            overlay.sync_geometry(region, recognizer.as_white)
            if was_visible:
                overlay.show()
            if ok:
                controller.reset_game_state()
            else:
                overlay.set_hud(f"Notice: {status_msg}", True)

        QTimer.singleShot(60, _capture_and_restore)

    def on_flip_side():
        new_side = recognizer.flip_orientation_only()
        overlay.sync_geometry(recognizer.region or overlay.region, new_side)
        controller.on_side_flipped()

    bridge.corner_mark_requested.connect(on_mark_corner)
    bridge.calibrate_requested.connect(lambda: run_calibration(forced_side=None))
    bridge.flip_requested.connect(on_flip_side)

    def on_key_press(key):
        ch = getattr(key, "char", None)
        if ch in ("b", "B"):
            bridge.corner_mark_requested.emit()
        elif ch in ("k", "K"):
            bridge.calibrate_requested.emit()
        elif ch in ("g", "G"):
            bridge.recalculate_game_requested.emit()
        elif ch in ("f", "F"):
            bridge.flip_requested.emit()
        elif ch in ("]", "+", "="):
            bridge.elo_change_requested.emit(ELO_STEP)
        elif ch in ("[", "-", "_"):
            bridge.elo_change_requested.emit(-ELO_STEP)
        elif ch in ("m", "M"):
            bridge.toggle_dual_arrows_requested.emit()
        elif ch in ("h", "H"):
            bridge.toggle_visibility_requested.emit()

    listener = keyboard.Listener(on_press=on_key_press)
    listener.daemon = True
    listener.start()

    LOG.info("Overlay started. Logs saved to chess_overlay.log")
    LOG.info("Hotkeys: [B] Mark 2 Corners (Roblox) | [K] Calibrate Start Board | [G] Recalculate Game | [F] Flip | [H] Hide")
    worker = threading.Thread(target=controller.sync_and_analyze, daemon=True)
    worker.start()

    sys.exit(app.exec())