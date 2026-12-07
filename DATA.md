# Preparing clinical data

If you already have the prepared splits, pass their directory to `python -m cape.clinical` with `--data`. To create the splits from authorized harmonized inputs, set the corresponding source variable to your local input path and run the command for your study.

```bash
python -m cape.prepare adni --source "$ADNI_SOURCE" --output data/adni
python -m cape.prepare oai --source "$OAI_SOURCE" --output data/oai
python -m cape.prepare iliadd --source "$ILIADD_SOURCE" --output data/iliadd
```

WOMAC and KLG share the OAI splits. Keep clinical inputs and generated files in private storage.

For a new dataset, copy the closest dataset JSON in `configs/` and adapt the loader and command-line entry points to recognize it. [Configuration guidance](README.md#data-preparation-and-configuration)
