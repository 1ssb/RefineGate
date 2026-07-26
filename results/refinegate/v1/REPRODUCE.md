# Reproduce the RefineGate v1 protocol stop

```bash
cd /home/rudra/projects/question_me_hard
conda env create -f environments/refinegate-v1.yml
conda run -n refinegate-v1 bash experiments/run_refinegate_v1.sh --resume
conda run -n refinegate-v1 python experiments/verify_refinegate_v1.py \
  --study-directory results/refinegate/v1 \
  --decision REFINEGATE_FINAL_DECISION.json
sha256sum -c results/refinegate/v1/SHA256SUMS
```

The runner stops after the native-selection semantics failure. It does not
materialize datasets or run captures, oracle fitting, probes, replay, or
analysis.
