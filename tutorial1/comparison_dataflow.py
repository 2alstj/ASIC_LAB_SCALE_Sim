import math
import numpy as np
import matplotlib.pyplot as plt

from scalesim.utilities.scalesim_report import ScalesimReport as reporter

def plot_stacked_bar(x_labels, y_series_np, legends, title, y_axis_label):
    x = np.arange(len(x_labels))
    bottom = np.zeros(len(x_labels))

    for i in range(y_series_np.shape[1]):
        plt.bar(x, y_series_np[:, i], bottom=bottom, label=legends[i])
        bottom += y_series_np[:, i]

    plt.xticks(x, x_labels)
    plt.title(title)
    plt.ylabel(y_axis_label)
    plt.legend()
    plt.show()

# 데이터 로드
os_rpt = reporter()
ws_rpt = reporter()
is_rpt = reporter()

os_rpt.load_data('/scale_example_run_64x64_os')
ws_rpt.load_data('/scale_example_run_64x64_ws')
is_rpt.load_data('/scale_example_run_64x64_is')

os_runtimes = os_rpt.get_compute_cycles_all_layer()
ws_runtimes = ws_rpt.get_compute_cycles_all_layer()
is_runtimes = is_rpt.get_compute_cycles_all_layer()

# plotting 준비
x_tick_labels = ['64x64_OS', '64x64_WS', '64x64_IS']
y_legend = ['Layer0','Layer1','Layer2','Layer3','Layer4']

all_y = np.vstack([os_runtimes, ws_runtimes, is_runtimes])
y_series = all_y

# 실행
plot_stacked_bar(
    x_tick_labels,
    y_series_np=y_series,
    legends=y_legend,
    title="Runtime vs dataflow",
    y_axis_label="Runtime (cycles)"
)