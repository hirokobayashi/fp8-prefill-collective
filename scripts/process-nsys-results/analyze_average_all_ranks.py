import sqlite3
import sys

import pandas as pd


def get_all_worker_pids(conn):
    """Decode(Graph実行)を行っている全WorkerのPIDを取得"""
    query = """
    SELECT DISTINCT globalPid
    FROM CUPTI_ACTIVITY_KIND_KERNEL
    WHERE graphId IS NOT NULL AND graphId > 0
    """
    df = pd.read_sql_query(query, conn)
    return df["globalPid"].tolist()


def merge_intervals_and_sum(df):
    """オーバーラップを考慮してGPU稼働時間を計算"""
    if df.empty:
        return 0
    intervals = df[["start_ns", "end_ns"]].values.tolist()
    intervals.sort(key=lambda x: x[0])

    merged = []
    if intervals:
        curr_start, curr_end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start < curr_end:
                curr_end = max(curr_end, next_end)
            else:
                merged.append((curr_start, curr_end))
                curr_start, curr_end = next_start, next_end
        merged.append((curr_start, curr_end))

    return sum(end - start for start, end in merged)


def analyze_average_breakdown(db_path):
    conn = sqlite3.connect(db_path)

    try:
        pids = get_all_worker_pids(conn)
        if not pids:
            print("No worker processes found.")
            return

        print(f"Aggregating data from {len(pids)} ranks...")

        # 全プロセスのデータを蓄積するための辞書
        # key: kernel_name, value: list of durations (one per pid)
        kernel_stats = {}

        total_wall_times = []
        total_active_times = []
        total_idle_times = []

        for pid in pids:
            query = f"""
            SELECT
                k.start AS start_ns,
                k.end   AS end_ns,
                (k.end - k.start) AS duration_ns,
                k.graphId,
                s_dem.value AS demangled_name,
                s_short.value AS short_name
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            LEFT JOIN StringIds AS s_dem ON k.demangledName = s_dem.id
            LEFT JOIN StringIds AS s_short ON k.shortName = s_short.id
            WHERE k.globalPid = {pid}
            ORDER BY k.start ASC
            """
            df = pd.read_sql_query(query, conn)
            if df.empty:
                continue

            df["kernel_name"] = (
                df["demangled_name"].fillna(df["short_name"]).fillna("Unknown")
            )

            # First Graph Kernel as the boundary for prefill
            df_graph = df[df["graphId"].notnull() & (df["graphId"] > 0)]
            if df_graph.empty:
                continue

            boundary_ns = df_graph.iloc[0]["start_ns"]

            df_prefill = df[df["start_ns"] < boundary_ns].copy()
            if df_prefill.empty:
                continue

            start_ns = df_prefill["start_ns"].min()
            wall_ns = boundary_ns - start_ns
            active_ns = merge_intervals_and_sum(df_prefill)
            idle_ns = wall_ns - active_ns

            total_wall_times.append(wall_ns)
            total_active_times.append(active_ns)
            total_idle_times.append(idle_ns)

            # Per-kernel duration aggregation
            grouped = df_prefill.groupby("kernel_name")["duration_ns"].sum()
            for name, duration in grouped.items():
                if name not in kernel_stats:
                    kernel_stats[name] = 0
                kernel_stats[name] += duration

        num_ranks = len(total_wall_times)
        if num_ranks == 0:
            print("No valid prefill data to analyze.")
            return

        avg_wall_ns = sum(total_wall_times) / num_ranks
        avg_active_ns = sum(total_active_times) / num_ranks
        avg_idle_ns = sum(total_idle_times) / num_ranks

        print(f"\n=== Average Prefill Stats (Across {num_ranks} Ranks) ===")
        print(f"  Avg Duration    : {avg_wall_ns / 1e6:,.2f} ms")
        print(f"  Avg Active GPU  : {avg_active_ns / 1e6:,.2f} ms")
        print(f"  Avg Idle/Bubble : {avg_idle_ns / 1e6:,.2f} ms")
        print(f"  Avg Utilization : {(avg_active_ns / avg_wall_ns) * 100:.1f}%")
        print("-" * 80)

        summary_rows = []

        for name, total_duration in kernel_stats.items():
            avg_duration = total_duration / num_ranks
            ratio = (avg_duration / avg_wall_ns) * 100
            summary_rows.append(
                {"kernel_name": name, "avg_time_ms": avg_duration / 1e6, "ratio": ratio}
            )

        summary_rows.append(
            {
                "kernel_name": ">> [Average Idle / Bubbles]",
                "avg_time_ms": avg_idle_ns / 1e6,
                "ratio": (avg_idle_ns / avg_wall_ns) * 100,
            }
        )

        df_summary = pd.DataFrame(summary_rows)
        df_summary = df_summary.sort_values("avg_time_ms", ascending=False)

        print(f"{'Kernel Name':<60} | {'Avg Time':>10} | {'Ratio':>6}")
        print("-" * 82)

        nccl_sum_ratio = 0.0

        for _, row in df_summary.head(15).iterrows():  # Top 15
            if row["ratio"] > 0.1:
                name = row["kernel_name"]
                disp_name = (name[:57] + "..") if len(name) > 57 else name
                print(
                    f"{disp_name:<60} | {row['avg_time_ms']:10.2f} | {row['ratio']:5.1f}%"
                )

        # Categorize and summarize communication vs compute
        is_nccl = df_summary["kernel_name"].str.contains(
            "nccl|AllReduce", case=False, na=False
        )

        is_kernel = df_summary["kernel_name"] != ">> [Average Idle / Bubbles]"

        avg_nccl_ms = df_summary[is_nccl & is_kernel]["avg_time_ms"].sum()
        avg_compute_ms = avg_active_ns / 1e6 - avg_nccl_ms

        print("-" * 82)
        print("Summary of Averages:")
        print(
            f"  Communication (NCCL) : {avg_nccl_ms:6.2f} ms ({avg_nccl_ms / (avg_wall_ns / 1e6) * 100:.1f}%)"
        )
        print(
            f"  Compute (GEMM, etc.) : {avg_compute_ms:6.2f} ms ({avg_compute_ms / (avg_wall_ns / 1e6) * 100:.1f}%)"
        )
        print(
            f"  Idle / Overhead      : {avg_idle_ns / 1e6:6.2f} ms ({(avg_idle_ns) / (avg_wall_ns / 1e6) * 100:.1f}%)"
        )
        print("-" * 82)

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
    finally:
        conn.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_average_all_ranks.py <sqlite_file>")
    else:
        analyze_average_breakdown(sys.argv[1])
