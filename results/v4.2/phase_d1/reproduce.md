# Phase D.1 Exact Reproduction Commands

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
python -m src.run_pipeline_phase_d1 --dev
python -m src.run_pipeline_phase_d1 --full --frozen-manifest results/v4.2/phase_d1/frozen_manifest.json
python -m src.run_pipeline_phase_d1 --replay results/v4.2/phase_d1/manifest.json
```
