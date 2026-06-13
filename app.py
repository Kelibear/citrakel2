import sys
import os
import cv2
import numpy as np
import pandas as pd
import math

os.environ["QT_FONT_DPI"] = "96"

from PyQt5.QtWidgets import *
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QHeaderView

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt

from skimage.filters import threshold_otsu


# ==============================
# METRICS
# ==============================
def calculate_metrics(gray):
    contrast = np.std(gray)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F).var()

    noise = np.std(gray[0:50, 0:50])

    signal = np.mean(gray)
    snr = signal / (noise + 1e-8)

    roi1 = gray[50:100, 50:100]
    roi2 = gray[150:200, 150:200]

    cnr = abs(np.mean(roi1) - np.mean(roi2)) / (noise + 1e-8)

    return {
        "Kontras": contrast,
        "Resolusi": laplacian,
        "Noise": noise,
        "SNR": snr,
        "CNR": cnr
    }


# ==============================
# INTERPRETASI
# ==============================
def interpret(name, before, after):

    if after > before:

        if name == "Kontras":
            return f"Dari {before:.2f} ke {after:.2f}, kontras meningkat sehingga detail citra lebih jelas."

        elif name == "Resolusi":
            return f"Dari {before:.2f} ke {after:.2f}, ketajaman citra meningkat."

        elif name == "SNR":
            return f"Dari {before:.2f} ke {after:.2f}, kualitas sinyal meningkat dan noise lebih kecil."

        elif name == "CNR":
            return f"Dari {before:.2f} ke {after:.2f}, perbedaan antar objek lebih terlihat."

        elif name == "Noise":
            return f"Dari {before:.2f} ke {after:.2f}, noise bertambah sehingga kualitas citra menurun."

    elif after < before:

        if name == "Noise":
            return f"Dari {before:.2f} ke {after:.2f}, noise berkurang sehingga citra lebih bersih."

        return f"Dari {before:.2f} ke {after:.2f}, terjadi penurunan kualitas pada parameter ini."

    return "Tidak ada perubahan signifikan."


# ==============================
# KESIMPULAN
# ==============================
def make_conclusion(before, after):

    score = 0

    if after["Kontras"] > before["Kontras"]:
        score += 1

    if after["Resolusi"] > before["Resolusi"]:
        score += 1

    if after["SNR"] > before["SNR"]:
        score += 1

    if after["CNR"] > before["CNR"]:
        score += 1

    if after["Noise"] < before["Noise"]:
        score += 1

    if score >= 4:
        return "Kualitas citra meningkat signifikan."

    elif score >= 2:
        return "Kualitas citra meningkat sebagian."

    else:
        return "Kualitas citra tidak membaik atau menurun."


# ==============================
# APP
# ==============================
class App(QWidget):

    def __init__(self):

        super().__init__()

        self.setWindowTitle("Analisis Citra Medis FINAL PRO")
        self.setGeometry(100, 100, 1600, 900)

        self.image = None
        self.steps = []

        main = QHBoxLayout()

        # ====================================
        # LEFT PANEL
        # ====================================
        left = QVBoxLayout()

        self.theme_selector = QComboBox()
        self.theme_selector.addItems(["Dark Mode", "Light Mode"])
        self.theme_selector.currentIndexChanged.connect(self.change_theme)

        self.btn_load = QPushButton("Upload Gambar")
        self.btn_load.clicked.connect(self.load_image)

        self.blur = QSlider(Qt.Horizontal)
        self.blur.setMaximum(10)

        self.noise = QSlider(Qt.Horizontal)
        self.noise.setMaximum(50)

        self.cb_artifact = QCheckBox("Artefak")
        self.cb_distortion = QCheckBox("Distorsi")
        self.cb_hist = QCheckBox("Histogram EQ")
        self.cb_enhance = QCheckBox("Enhancement")
        self.cb_segment = QCheckBox("Segmentasi")

        self.btn_process = QPushButton("Proses")
        self.btn_process.clicked.connect(self.process)

        self.btn_save = QPushButton("Simpan Hasil (ALL)")
        self.btn_save.clicked.connect(self.save_results)

        widgets = [
            QLabel("Tema"),
            self.theme_selector,

            self.btn_load,

            QLabel("Blur"),
            self.blur,

            QLabel("Noise"),
            self.noise,

            self.cb_artifact,
            self.cb_distortion,
            self.cb_hist,
            self.cb_enhance,
            self.cb_segment,

            self.btn_process,
            self.btn_save
        ]

        for w in widgets:
            left.addWidget(w)

        # ====================================
        # RIGHT PANEL
        # ====================================
        right = QVBoxLayout()

        # IMAGE AREA
        self.scroll = QScrollArea()

        self.scroll_widget = QWidget()

        self.grid = QGridLayout()

        self.scroll_widget.setLayout(self.grid)

        self.scroll.setWidget(self.scroll_widget)
        self.scroll.setWidgetResizable(True)

        self.scroll.setMinimumHeight(450)

        # TABLE
        self.table = QTableWidget()

        self.table.setColumnCount(4)

        self.table.setHorizontalHeaderLabels([
            "Parameter",
            "Original",
            "Akhir",
            "Keterangan"
        ])

        header = self.table.horizontalHeader()

        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)

        self.table.setMinimumHeight(220)

        # GRAPH
        self.figure = plt.figure(figsize=(8, 4))

        self.canvas = FigureCanvas(self.figure)

        self.canvas.setMaximumHeight(320)

        # CONCLUSION
        self.conclusion = QLabel("Kesimpulan akan muncul di sini")

        self.conclusion.setWordWrap(True)

        self.conclusion.setFont(QFont("Arial", 12))

        # ADD
        right.addWidget(self.scroll)
        right.addWidget(self.table)
        right.addWidget(self.canvas)
        right.addWidget(self.conclusion)

        right.setStretch(0, 5)
        right.setStretch(1, 2)
        right.setStretch(2, 2)
        right.setStretch(3, 1)

        main.addLayout(left, 1)
        main.addLayout(right, 4)

        self.setLayout(main)

        self.set_dark_mode()

    # ====================================
    # DARK MODE
    # ====================================
    def set_dark_mode(self):

        self.setStyleSheet("""

        QWidget {
            background-color: #121212;
            color: white;
            font-size: 11px;
        }

        QPushButton {
            background-color: #1e1e1e;
            border: 1px solid white;
            padding: 6px;
            color: white;
        }

        QPushButton:hover {
            background-color: #333333;
        }

        QSlider::groove:horizontal {
            background: #444;
            height: 6px;
        }

        QSlider::handle:horizontal {
            background: white;
            width: 12px;
        }

        QComboBox {
            background-color: #1e1e1e;
            border: 1px solid white;
            padding: 4px;
            color: white;
        }

        QScrollArea {
            border: 1px solid white;
        }

        QLabel {
            color: white;
        }

        QTableWidget {
            background-color: #121212;
            color: white;
            gridline-color: white;
            border: 1px solid white;
        }

        QHeaderView::section {
            background-color: #1e1e1e;
            color: white;
            border: 1px solid white;
            padding: 4px;
        }

        QTableCornerButton::section {
            background-color: #1e1e1e;
            border: 1px solid white;
        }

        """)

    # ====================================
    # LIGHT MODE
    # ====================================
    def set_light_mode(self):

        self.setStyleSheet("""

        QWidget {
            background-color: #f5f5f5;
            color: black;
            font-size: 11px;
        }

        QPushButton {
            background-color: white;
            border: 1px solid black;
            padding: 6px;
            color: black;
        }

        QPushButton:hover {
            background-color: #dddddd;
        }

        QComboBox {
            background-color: white;
            border: 1px solid black;
            padding: 4px;
            color: black;
        }

        QTableWidget {
            background-color: white;
            color: black;
            gridline-color: black;
            border: 1px solid black;
        }

        QHeaderView::section {
            background-color: #dddddd;
            color: black;
            border: 1px solid black;
        }

        """)

    # ====================================
    def change_theme(self):

        if self.theme_selector.currentText() == "Dark Mode":
            self.set_dark_mode()

        else:
            self.set_light_mode()

    # ====================================
    # LOAD IMAGE
    # ====================================
    def load_image(self):

        path, _ = QFileDialog.getOpenFileName()

        if path:
            self.image = cv2.imread(path)

    # ====================================
    # PROCESS
    # ====================================
    def process(self):

        if self.image is None:
            return

        # CLEAR OLD
        for i in reversed(range(self.grid.count())):
            self.grid.itemAt(i).widget().setParent(None)

        self.steps = []

        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        self.steps.append(("Original", gray.copy()))

        # BLUR
        if self.blur.value() > 0:

            gray = cv2.GaussianBlur(
                gray,
                (self.blur.value() * 2 + 1,) * 2,
                0
            )

            self.steps.append(("Blur", gray.copy()))

        # NOISE
        if self.noise.value() > 0:

            n = np.random.normal(
                0,
                self.noise.value(),
                gray.shape
            )

            gray = np.clip(gray + n, 0, 255).astype(np.uint8)

            self.steps.append(("Noise", gray.copy()))

        # ARTEFAK
        if self.cb_artifact.isChecked():

            for _ in range(5):

                x = np.random.randint(0, gray.shape[1])

                cv2.line(
                    gray,
                    (x, 0),
                    (x, gray.shape[0]),
                    255,
                    1
                )

            self.steps.append(("Artefak", gray.copy()))

        # DISTORTION
        if self.cb_distortion.isChecked():

            gray = cv2.flip(gray, 1)

            self.steps.append(("Distorsi", gray.copy()))

        # HIST EQ
        if self.cb_hist.isChecked():

            gray = cv2.equalizeHist(gray)

            self.steps.append(("Histogram EQ", gray.copy()))

        # ENHANCEMENT
        if self.cb_enhance.isChecked():

            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])

            gray = cv2.filter2D(gray, -1, kernel)

            self.steps.append(("Enhancement", gray.copy()))

        # SEGMENTATION
        if self.cb_segment.isChecked():

            t = threshold_otsu(gray)

            gray = (gray > t).astype(np.uint8) * 255

            self.steps.append(("Segmentasi", gray.copy()))

        # ====================================
        # DISPLAY IMAGES
        # ====================================
        for i, (title, img) in enumerate(self.steps):

            h, w = img.shape

            qimg = QImage(
                img.data,
                w,
                h,
                w,
                QImage.Format_Grayscale8
            )

            pix = QPixmap.fromImage(qimg).scaled(
                320,
                240,
                Qt.KeepAspectRatio
            )

            label = QLabel(title)
            label.setAlignment(Qt.AlignCenter)

            img_label = QLabel()
            img_label.setPixmap(pix)

            layout = QVBoxLayout()

            widget = QWidget()

            layout.addWidget(label)
            layout.addWidget(img_label)

            widget.setLayout(layout)

            self.grid.addWidget(widget, i // 3, i % 3)

        # ====================================
        # ANALYSIS
        # ====================================
        before = calculate_metrics(self.steps[0][1])

        after = calculate_metrics(self.steps[-1][1])

        self.table.setRowCount(5)

        for i, key in enumerate(before.keys()):

            self.table.setItem(
                i,
                0,
                QTableWidgetItem(key)
            )

            self.table.setItem(
                i,
                1,
                QTableWidgetItem(f"{before[key]:.2f}")
            )

            self.table.setItem(
                i,
                2,
                QTableWidgetItem(f"{after[key]:.2f}")
            )

            self.table.setItem(
                i,
                3,
                QTableWidgetItem(
                    interpret(key, before[key], after[key])
                )
            )

        self.table.resizeRowsToContents()

        # ====================================
        # GRAPH
        # ====================================
        self.figure.clear()

        ax = self.figure.add_subplot(111)

        # DARK/LIGHT MODE GRAPH
        if self.theme_selector.currentText() == "Dark Mode":

            self.figure.patch.set_facecolor("#121212")

            ax.set_facecolor("#121212")

            ax.tick_params(colors='white')

            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')

            for spine in ax.spines.values():
                spine.set_color('white')

            legend_color = "white"

        else:

            self.figure.patch.set_facecolor("white")

            ax.set_facecolor("white")

            ax.tick_params(colors='black')

            for spine in ax.spines.values():
                spine.set_color('black')

            legend_color = "black"

        labels = list(before.keys())

        x = np.arange(len(labels))

        ax.bar(
            x - 0.2,
            list(before.values()),
            0.4,
            label="Original"
        )

        ax.bar(
            x + 0.2,
            list(after.values()),
            0.4,
            label="Akhir"
        )

        ax.set_xticks(x)

        ax.set_xticklabels(labels)

        legend = ax.legend()

        for text in legend.get_texts():
            text.set_color(legend_color)

        self.canvas.draw()

        # ====================================
        # CONCLUSION
        # ====================================
        self.conclusion.setText(
            "KESIMPULAN: " +
            make_conclusion(before, after)
        )

    # ====================================
    # SAVE RESULTS
    # ====================================
    def save_results(self):

        if len(self.steps) == 0:

            QMessageBox.warning(
                self,
                "Error",
                "Belum ada hasil!"
            )

            return

        folder = QFileDialog.getExistingDirectory(
            self,
            "Pilih Folder"
        )

        if not folder:
            return

        # SAVE STEP IMAGES
        for i, (name, img) in enumerate(self.steps):

            cv2.imwrite(
                f"{folder}/{i+1:02d}_{name}.png",
                img
            )

        # SAVE GRAPH
        self.figure.savefig(f"{folder}/grafik.png")

        # SAVE TABLE
        data = []

        for row in range(self.table.rowCount()):

            data.append([
                self.table.item(row, 0).text(),
                self.table.item(row, 1).text(),
                self.table.item(row, 2).text(),
                self.table.item(row, 3).text()
            ])

        df = pd.DataFrame(
            data,
            columns=[
                "Parameter",
                "Original",
                "Akhir",
                "Keterangan"
            ]
        )

        df.to_csv(
            f"{folder}/analisis.csv",
            index=False
        )

        # SAVE CONCLUSION
        with open(
            f"{folder}/kesimpulan.txt",
            "w"
        ) as f:

            f.write(self.conclusion.text())

        # ====================================
        # SAVE COLLAGE
        # ====================================
        images = [img for _, img in self.steps]

        titles = [name for name, _ in self.steps]

        h, w = images[0].shape

        cols = 3

        rows = math.ceil(len(images) / cols)

        canvas = np.ones(
            (rows * h, cols * w),
            dtype=np.uint8
        ) * 255

        for i, img in enumerate(images):

            r = i // cols
            c = i % cols

            canvas[
                r*h:(r+1)*h,
                c*w:(c+1)*w
            ] = img

        canvas = cv2.cvtColor(
            canvas,
            cv2.COLOR_GRAY2BGR
        )

        for i, title in enumerate(titles):

            r = i // cols
            c = i % cols

            cv2.putText(
                canvas,
                title,
                (c*w + 10, r*h + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imwrite(
            f"{folder}/hasil_gabungan.png",
            canvas
        )

        QMessageBox.information(
            self,
            "Sukses",
            "Semua hasil berhasil disimpan!"
        )


# ==============================
# RUN
# ==============================
if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = App()

    window.show()

    sys.exit(app.exec_())