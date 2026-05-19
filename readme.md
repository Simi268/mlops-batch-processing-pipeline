# ML/MLOps Batch Processing Task

A minimal MLOps-style batch pipeline in Python that:

- Loads config from YAML
- Reads OHLCV CSV data
- Computes rolling mean on `close`
- Generates binary signals
- Writes metrics and logs
- Runs locally and in Docker