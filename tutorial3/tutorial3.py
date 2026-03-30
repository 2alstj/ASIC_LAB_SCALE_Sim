import os
import numpy as np
import matplotlib.pyplot as plt

from scalesim.topology_utils import topologies
from scalesim.scale_config import scale_config
from scalesim.layout_utils import layouts as layout_utils
from scalesim.compute.operand_matrix import operand_matrix
from scalesim.compute.systolic_compute_os import systolic_compute_os                    #you can change os, is, ws here
from scalesim.memory.double_buffered_scratchpad_mem import double_buffered_scratchpad


def _build_non_empty_ranges(dim_size, num_splits):
    split_indices = np.array_split(np.arange(dim_size), num_splits)
    ranges = []
    for idx_arr in split_indices:
        if idx_arr.size == 0:
            continue
        start = int(idx_arr[0])
        end = int(idx_arr[-1]) + 1
        ranges.append((start, end))
    return ranges


def run_distributed_layouts():
    topo_file = "topologies/conv_nets/test.csv"
    config_file = "configs/scale.cfg"

    if not os.path.exists(topo_file) or not os.path.exists(config_file):
        print("에러: topo_file 또는 config_file 경로를 찾을 수 없습니다.")
        print("SCALE-Sim 원본 폴더 내에서 실행하거나 경로를 수정해주세요.")
        return

    top = topologies()
    top.load_arrays(topofile=topo_file)
    conf = scale_config()
    conf.read_conf_file(conf_file_in=config_file)

    split_layouts = {
        "1x4 Layout": (1, 4),
        "4x1 Layout": (4, 1),
        "2x2 Layout": (2, 2),
    }

    for layer_id in range(3) : 
        layer_name = top.get_layer_name(layer_id)
        print(f"[{layer_name}] 레이어에 대해 시뮬레이션을 시작합니다...\n")

        op = operand_matrix()
        op.set_params(
            config_obj=conf,
            topoutil_obj=top,
            layoututil_obj=layout_utils(),
            layer_id=layer_id,
        )
        _, ifm = op.get_ifmap_matrix()
        _, filt = op.get_filter_matrix()
        _, ofm = op.get_ofmap_matrix()

        results_cycles = []
        results_dram_ifmap = []
        results_dram_filter = []
        results_dram_ofmap = []
        results_util = []
        layout_names = []

        for layout_name, (split_r, split_k) in split_layouts.items():
            print(f"--- {layout_name} 시뮬레이션 중 ---")

            r_dim, _ = ifm.shape
            _, k_dim = filt.shape

            r_ranges = _build_non_empty_ranges(r_dim, split_r)
            k_ranges = _build_non_empty_ranges(k_dim, split_k)

            max_cycles = 0
            total_dram_ifmap = 0
            total_dram_filter = 0
            total_dram_ofmap = 0
            utilization_list = []

            for start_r, end_r in r_ranges:
                for start_k, end_k in k_ranges:

                    sub_ifm = ifm[start_r:end_r, :]
                    sub_filt = filt[:, start_k:end_k]
                    sub_ofm = ofm[start_r:end_r, start_k:end_k]

                    app = systolic_compute_os()
                    app.set_params(
                        config_obj=conf,
                        ifmap_op_mat=sub_ifm,
                        filter_op_mat=sub_filt,
                        ofmap_op_mat=sub_ofm,
                    )

                    mem = double_buffered_scratchpad()
                    ifmap_buf_kb, filter_buf_kb, ofmap_buf_kb = conf.get_mem_sizes()

                    estimate_bandwidth_mode = False
                    ifmap_backing_bw = 1
                    filter_backing_bw = 1
                    ofmap_backing_bw = 1
                    if conf.use_user_dram_bandwidth():
                        bws = conf.get_bandwidths_as_list()
                        ifmap_backing_bw = conf.ifmap_sram_bank_bandwidth
                        filter_backing_bw = conf.filter_sram_bank_bandwidth
                        ofmap_backing_bw = bws[0]
                    else:
                        _, arr_col = conf.get_array_dims()
                        estimate_bandwidth_mode = True
                        ifmap_backing_bw = 10
                        filter_backing_bw = 10
                        ofmap_backing_bw = arr_col

                    mem.set_params(
                        word_size=1,
                        ifmap_buf_size_bytes=1024 * ifmap_buf_kb,
                        filter_buf_size_bytes=1024 * filter_buf_kb,
                        ofmap_buf_size_bytes=1024 * ofmap_buf_kb,
                        rd_buf_active_frac=0.5,
                        wr_buf_active_frac=0.5,
                        ifmap_backing_buf_bw=ifmap_backing_bw,
                        filter_backing_buf_bw=filter_backing_bw,
                        ofmap_backing_buf_bw=ofmap_backing_bw,
                        verbose=False,
                        estimate_bandwidth_mode=estimate_bandwidth_mode,
                        config=conf,
                        topo=top,
                    )

                    if conf.use_user_dram_bandwidth():
                        ifmap_prefetch_mat, filter_prefetch_mat = app.get_prefetch_matrices()
                        mem.set_read_buf_prefetch_matrices(
                            ifmap_prefetch_mat=ifmap_prefetch_mat,
                            filter_prefetch_mat=filter_prefetch_mat,
                        )

                    ifmap_demand_mat, filter_demand_mat, ofmap_demand_mat = app.get_demand_matrices()
                    mem.service_memory_requests(ifmap_demand_mat, filter_demand_mat, ofmap_demand_mat)

                    max_cycles = max(max_cycles, mem.get_total_compute_cycles())

                    _, _, ifm_dram_reads = mem.get_ifmap_dram_details()
                    _, _, filter_dram_reads = mem.get_filter_dram_details()
                    _, _, ofm_dram_writes = mem.get_ofmap_dram_details()
                    total_dram_ifmap += ifm_dram_reads
                    total_dram_filter += filter_dram_reads
                    total_dram_ofmap += ofm_dram_writes

                    utilization_list.append(app.get_avg_compute_utilization() * 100.0)

            avg_util = sum(utilization_list) / len(utilization_list)
            total_dram_accesses = total_dram_ifmap + total_dram_filter + total_dram_ofmap

            results_cycles.append(max_cycles)
            results_dram_ifmap.append(total_dram_ifmap)
            results_dram_filter.append(total_dram_filter)
            results_dram_ofmap.append(total_dram_ofmap)
            results_util.append(avg_util)
            layout_names.append(layout_name)

            print(
                f"완료! -> 사이클: {max_cycles}, DRAM 접근량: {total_dram_accesses}\n"
                f"\ttotal_dram_ifmap: {total_dram_ifmap}\n"
                f"\ttotal_dram_filter: {total_dram_filter}\n"
                f"\ttotal_dram_ofmap: {total_dram_ofmap}\n"
                f"평균 사용률: {avg_util:.2f}%\n"
            )

        plot_results(
            layout_names,
            results_cycles,
            results_dram_ifmap,
            results_dram_filter,
            results_dram_ofmap,
            results_util,
        )


def plot_results(labels, cycles, dram_ifmap, dram_filter, dram_ofmap, util):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    color = "tab:blue"
    ax1.set_title("Runtime & Utilization Comparison")
    ax1.bar(labels, cycles, color=color, width=0.4, label="Total Cycles")
    ax1.set_ylabel("Total Cycles (Lower is better)", color=color)
    ax1.tick_params(axis="y", labelcolor=color)

    ax1_util = ax1.twinx()
    color_util = "tab:red"
    ax1_util.plot(
        labels,
        util,
        color=color_util,
        marker="o",
        linestyle="dashed",
        linewidth=2,
        label="Utilization (%)",
    )
    ax1_util.set_ylabel("Avg Compute Utilization (%)", color=color_util)
    ax1_util.tick_params(axis="y", labelcolor=color_util)

    ax2.set_title("DRAM Access Breakdown")
    ax2.bar(labels, dram_ifmap, color="tab:green", width=0.5, label="DRAM_IFMAP")
    ax2.bar(
        labels,
        dram_filter,
        bottom=dram_ifmap,
        color="tab:orange",
        width=0.5,
        label="DRAM_FILTER",
    )
    dram_ifmap_filter = np.asarray(dram_ifmap) + np.asarray(dram_filter)
    ax2.bar(
        labels,
        dram_ofmap,
        bottom=dram_ifmap_filter,
        color="tab:purple",
        width=0.5,
        label="DRAM_OFMAP",
    )
    ax2.set_ylabel("Number of DRAM Words Accessed (Lower is better)")
    ax2.legend()

    fig.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)
    


if __name__ == "__main__":
    run_distributed_layouts()
    plt.show()
