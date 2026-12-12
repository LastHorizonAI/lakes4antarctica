"""Run one command, poll its RSS (process + children) every 2 s, log the peak, and stop it (only our own child)
if it exceeds --limit-gb. Usage: runmon.py --limit-gb 4 --log run.peak -- cmd args..."""
import argparse, os, subprocess, sys, time, signal
ap = argparse.ArgumentParser(); ap.add_argument("--limit-gb", type=float, default=4.0); ap.add_argument("--log", required=True)
ap.add_argument("cmd", nargs=argparse.REMAINDER); a = ap.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
p = subprocess.Popen(cmd, start_new_session=True)
def tree_rss(pid):
    tot = 0; pids = [pid]
    while pids:
        q = pids.pop()
        try:
            for l in open(f"/proc/{q}/status"):
                if l.startswith("VmRSS:"): tot += int(l.split()[1]) * 1024
            for t in os.listdir(f"/proc/{q}/task"):
                try: pids += [int(c) for c in open(f"/proc/{q}/task/{t}/children").read().split()]
                except OSError: pass
        except OSError: pass
    return tot
peak = 0; killed = False
while p.poll() is None:
    r = tree_rss(p.pid); peak = max(peak, r)
    if r > a.limit_gb * 2**30:
        os.killpg(p.pid, signal.SIGTERM); killed = True; break
    time.sleep(2)
rc = p.wait()
open(a.log, "a").write(f"{time.strftime('%F %T')} rc={rc} peak_rss_gb={peak/2**30:.2f} limit={a.limit_gb} killed_by_limit={killed} cmd={' '.join(cmd)}\n")
sys.exit(rc if not killed else 99)
