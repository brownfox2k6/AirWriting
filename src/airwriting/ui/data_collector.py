"""PyQt6 Data Collector Mode widget with target prompt, rest break banner, & commit preview."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from PyQt6.QtCore import QPointF, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QKeyEvent, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from airwriting.config import AppConfig
from airwriting.core.collector import (
    DEFAULT_COLLECTION_DIR,
    DEFAULT_SAMPLES_PER_CHAR,
    DataCollectionSession,
)
from airwriting.core.trajectory import CharacterSample, TrajectoryValidationError
from airwriting.ui.visual_feedback import draw_stroke_polyline


class TrajectoryPreviewWidget(QWidget):
    """Compact stroke-colored preview canvas displaying a just-committed CharacterSample."""

    def __init__(self, *, parent: QWidget | None = None) -> None:
        super().__init__(cast(Any, parent))
        self._sample: CharacterSample | None = None
        self.setMinimumSize(180, 140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    @property
    def sample(self) -> CharacterSample | None:
        return self._sample

    def set_sample(self, sample: CharacterSample | None) -> None:
        self._sample = sample
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(15, 23, 42))

        margin = 12
        box = QRect(
            margin,
            margin,
            max(1, self.width() - 2 * margin),
            max(1, self.height() - 2 * margin),
        )
        painter.setPen(QPen(QColor(71, 85, 105), 1))
        painter.drawRect(box)

        if self._sample is None:
            painter.setPen(QColor(148, 163, 184))
            font = QFont()
            font.setPointSize(9)
            painter.setFont(font)
            painter.drawText(
                box,
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Viết ký tự rồi Commit để xem trước quỹ đạo",
            )
            painter.end()
            return

        for idx, stroke in enumerate(self._sample.strokes):
            pts = [
                QPointF(box.x() + pt.x * box.width(), box.y() + pt.y * box.height())
                for pt in stroke.points
            ]
            draw_stroke_polyline(painter, pts, stroke_index=idx, is_active=False)

        painter.end()


class DataCollectorWidget(QWidget):
    """Guided 36-character x 3-sample collection sidebar with break notice & Save/Retry preview."""

    session_started = pyqtSignal(str, arguments=["writer_id"])
    sample_saved = pyqtSignal(str, arguments=["file_path"])
    sample_discarded = pyqtSignal(arguments=[])
    break_prompted = pyqtSignal(int, int, arguments=["completed", "total"])
    session_completed = pyqtSignal(str, arguments=["writer_id"])

    def __init__(
        self,
        config: AppConfig,
        *,
        output_dir: Path | str = DEFAULT_COLLECTION_DIR,
        samples_per_char: int = DEFAULT_SAMPLES_PER_CHAR,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(cast(Any, parent))
        self._config = config
        self._output_dir = Path(output_dir)
        self._samples_per_char = samples_per_char
        self._session: DataCollectionSession | None = None
        self._pending_sample: CharacterSample | None = None
        self._pending_roi_size: tuple[int, int] | None = None

        # 1. Writer ID & session controls
        self.writer_id_input = QLineEdit(parent=self)
        self.writer_id_input.setPlaceholderText("Mã người viết ẩn danh (vd: W01)")
        self.writer_id_input.returnPressed.connect(self._on_start_clicked)

        self.start_session_button = QPushButton("Bắt đầu / Tiếp tục", parent=self)
        self.start_session_button.clicked.connect(self._on_start_clicked)

        self.session_status_label = QLabel(
            f"Nhập mã ẩn danh (W01..W10) · Thư mục lưu: {self._output_dir}",
            parent=self,
        )
        self.session_status_label.setWordWrap(True)

        # 2. Target prompt & progress
        self.target_char_label = QLabel("—", parent=self)
        target_font = QFont()
        target_font.setPointSize(42)
        target_font.setBold(True)
        self.target_char_label.setFont(target_font)
        self.target_char_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.stroke_hint_label = QLabel("Chưa bắt đầu phiên thu mẫu.", parent=self)
        self.stroke_hint_label.setWordWrap(True)
        self.stroke_hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        initial_total = len(config.characters.all_labels) * samples_per_char
        self.char_progress_label = QLabel(f"Mẫu ký tự: 0/{samples_per_char}", parent=self)
        self.total_progress_label = QLabel(f"Tiến độ: 0/{initial_total}", parent=self)

        self.progress_bar = QProgressBar(parent=self)
        self.progress_bar.setRange(0, initial_total)
        self.progress_bar.setValue(0)

        # 3. Mid-session break notice (inline so it never blocks headless tests)
        self.break_banner = QGroupBox("Nghỉ ngơi giữa 2 chặng (Tránh mỏi tay)", parent=self)
        self.break_message_label = QLabel(parent=self.break_banner)
        self.break_message_label.setWordWrap(True)
        self.resume_after_break_button = QPushButton(
            "Đã nghỉ xong — Tiếp tục Chặng 2",
            parent=self.break_banner,
        )
        self.resume_after_break_button.clicked.connect(self.acknowledge_break)
        break_layout = QVBoxLayout(self.break_banner)
        break_layout.addWidget(self.break_message_label)
        break_layout.addWidget(self.resume_after_break_button)
        self.break_banner.setVisible(False)

        # 4. Post-commit preview & Save / Retry buttons
        self.preview_widget = TrajectoryPreviewWidget(parent=self)
        self.preview_info_label = QLabel("Chờ mẫu Commit để xem lại...", parent=self)
        self.preview_info_label.setWordWrap(True)

        self.save_button = QPushButton("Lưu (Enter)", parent=self)
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_pending)

        self.retry_button = QPushButton("Viết lại (R)", parent=self)
        self.retry_button.setEnabled(False)
        self.retry_button.clicked.connect(self.retry_pending)

        self._build_layout()

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        writer_group = QGroupBox("Phiên thu thập dữ liệu (JSON ẩn danh)", parent=self)
        writer_layout = QVBoxLayout(writer_group)
        writer_row = QHBoxLayout()
        writer_row.addWidget(self.writer_id_input, stretch=1)
        writer_row.addWidget(self.start_session_button)
        writer_layout.addLayout(writer_row)
        writer_layout.addWidget(self.session_status_label)

        prompt_group = QGroupBox("Ký tự mục tiêu", parent=self)
        prompt_layout = QVBoxLayout(prompt_group)
        prompt_layout.addWidget(self.target_char_label)
        prompt_layout.addWidget(self.stroke_hint_label)
        progress_row = QHBoxLayout()
        progress_row.addWidget(self.char_progress_label)
        progress_row.addStretch(1)
        progress_row.addWidget(self.total_progress_label)
        prompt_layout.addLayout(progress_row)
        prompt_layout.addWidget(self.progress_bar)

        preview_group = QGroupBox("Xem lại quỹ đạo vừa Commit", parent=self)
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.addWidget(self.preview_widget)
        preview_layout.addWidget(self.preview_info_label)
        action_row = QHBoxLayout()
        action_row.addWidget(self.save_button)
        action_row.addWidget(self.retry_button)
        preview_layout.addLayout(action_row)

        root.addWidget(writer_group)
        root.addWidget(prompt_group)
        root.addWidget(self.break_banner)
        root.addWidget(preview_group)

    @property
    def session(self) -> DataCollectionSession | None:
        return self._session

    @property
    def pending_sample(self) -> CharacterSample | None:
        return self._pending_sample

    @property
    def has_pending_sample(self) -> bool:
        return self._pending_sample is not None

    @property
    def is_break_visible(self) -> bool:
        return not self.break_banner.isHidden()

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def set_config(self, config: AppConfig) -> None:
        """Update the config used when starting future sessions."""
        self._config = config

    def _on_start_clicked(self) -> None:
        try:
            self.start_session(self.writer_id_input.text())
        except ValueError as exc:
            self.session_status_label.setText(f"Lỗi: {exc}")

    def start_session(self, writer_id: str | None = None) -> DataCollectionSession:
        """Start or resume a collection session for ``writer_id`` without overwriting disk files."""
        raw_id = self.writer_id_input.text() if writer_id is None else writer_id
        session = DataCollectionSession(
            writer_id=raw_id,
            output_dir=self._output_dir,
            config=self._config,
            samples_per_char=self._samples_per_char,
        )
        self._session = session
        self.writer_id_input.setText(session.writer_id)
        self.writer_id_input.clearFocus()
        self._clear_pending()
        self.progress_bar.setRange(0, session.total_tasks)
        self._refresh_view()
        self.session_started.emit(session.writer_id)
        return session

    def handle_review_key(self, key: int) -> bool:
        """Handle Enter (Save / Resume Break) and R (Retry) shortcuts for the collector."""
        if self.has_pending_sample:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.save_pending()
                return True
            if key == Qt.Key.Key_R:
                self.retry_pending()
                return True
        elif self.is_break_visible and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.acknowledge_break()
            return True
        return False

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is not None and not event.isAutoRepeat() and self.handle_review_key(event.key()):
            event.accept()
            return
        super().keyPressEvent(event)

    def set_pending_sample(
        self,
        sample: CharacterSample,
        *,
        roi_size: tuple[int, int] | None = None,
    ) -> None:
        """Stage a newly committed trajectory for Save / Retry review."""
        if self._session is None:
            self.preview_info_label.setText("Hãy nhập mã người viết và bấm Bắt đầu trước khi lưu.")
            return
        if self._session.is_complete:
            self.preview_info_label.setText("Phiên thu mẫu đã hoàn thành 100%.")
            return
        if self._session.should_prompt_break:
            self.preview_info_label.setText("Hãy bấm Tiếp tục Chặng 2 sau khi nghỉ ngơi.")
            return

        self._pending_sample = sample
        self._pending_roi_size = roi_size
        self.preview_widget.set_sample(sample)
        self.preview_info_label.setText(
            f"Vừa vẽ: {sample.num_strokes} nét · {sample.duration_s:.2f}s — "
            "Bấm Lưu (Enter) hoặc Viết lại (R)."
        )
        self.save_button.setEnabled(True)
        self.retry_button.setEnabled(True)

    def save_pending(self) -> Path | None:
        """Validate and write the staged sample to JSON, advancing to the next target task."""
        if self._session is None or self._pending_sample is None:
            return None
        try:
            saved_path = self._session.save_current_sample(
                self._pending_sample,
                roi_size=self._pending_roi_size,
            )
        except (TrajectoryValidationError, FileExistsError, RuntimeError) as exc:
            self.preview_info_label.setText(f"Không thể lưu mẫu: {exc}")
            return None

        self._clear_pending()
        self._refresh_view()
        self.preview_info_label.setText(f"Đã lưu: {saved_path.name}")
        self.sample_saved.emit(str(saved_path))

        if self._session.should_prompt_break:
            self.break_prompted.emit(self._session.completed_count, self._session.total_tasks)
        if self._session.is_complete:
            self.session_completed.emit(self._session.writer_id)
        return saved_path

    def retry_pending(self) -> bool:
        """Discard the staged preview sample so the writer can draw the current character again."""
        if self._pending_sample is None:
            return False
        self._clear_pending()
        self.preview_info_label.setText("Đã hủy mẫu vừa vẽ — hãy viết lại ký tự hiện tại.")
        self.sample_discarded.emit()
        return True

    def acknowledge_break(self) -> None:
        """Dismiss the mid-session rest banner and resume Stage 2 collection."""
        if self._session is None:
            return
        self._session.acknowledge_break()
        self._refresh_view()

    def _clear_pending(self) -> None:
        self._pending_sample = None
        self._pending_roi_size = None
        self.preview_widget.set_sample(None)
        self.save_button.setEnabled(False)
        self.retry_button.setEnabled(False)

    def _refresh_view(self) -> None:
        session = self._session
        if session is None:
            return

        self.progress_bar.setValue(session.completed_count)
        self.session_status_label.setText(
            f"Người viết: {session.writer_id} · Đã lưu: "
            f"{session.completed_count}/{session.total_tasks} ({session.writer_dir})"
        )

        if session.should_prompt_break:
            self.break_message_label.setText(
                f"Bạn đã hoàn thành Chặng 1 ({session.completed_count}/{session.total_tasks} mẫu)! "
                "Hãy nghỉ tay 1–2 phút để tránh mỏi tay rồi bấm tiếp tục Chặng 2."
            )
            self.break_banner.setVisible(True)
        else:
            self.break_banner.setVisible(False)

        task = session.current_task
        if task is None:
            self.target_char_label.setText("✓")
            self.stroke_hint_label.setText("Hoàn thành toàn bộ bộ mẫu cho người viết này!")
            self.char_progress_label.setText(
                f"Mẫu ký tự: {session.samples_per_char}/{session.samples_per_char}"
            )
            self.total_progress_label.setText(
                f"Hoàn tất: {session.completed_count}/{session.total_tasks}"
            )
            return

        self.target_char_label.setText(task.label)
        self.stroke_hint_label.setText(task.stroke_hint)
        self.char_progress_label.setText(f"Mẫu ký tự: {task.sample_index}/{task.samples_per_char}")
        self.total_progress_label.setText(
            f"Chặng {task.stage}/2 — Tiến độ: {session.completed_count}/{session.total_tasks}"
        )
