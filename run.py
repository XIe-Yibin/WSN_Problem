# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark_experiments as rbe

for T in [2, 4]:
    data = rbe.build_4node_wsn(T=T)
    r = rbe.run_experiment(data, methods=["classic", "multicut", "accelerated"], verbose=1)
    for m in ["classic", "multicut", "accelerated"]:
        x = r[m]
        print("T=%d %-11s UB=%.6f LB=%.6f iters=%d converged=%s" % (
            T, m, x["UB"], x["LB"], x["iterations"], x["converged"]))
