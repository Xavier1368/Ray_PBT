# Ray PBT

This repository contains an implementation of Population Based Training (PBT) using Ray, with support for LoRA (Low-Rank Adaptation) dynamic switching. 

## Structure

- **`Resnet/`**: Contains the PBT implementation for ResNet models (e.g., resnet-18, resnet-50).
- **`Bert/`**: Contains the PBT implementation for BERT models (e.g., MobileBERT).

## Setup

1. **Install Dependencies**: Ensure you have Python installed, then install the required packages using the `requirements.txt` file:
   ```bash
   pip install -r requirements.txt
   ```
2. **Ray Cluster**: Start your Ray cluster. Note the IP address of your head node.
3. **Configuration**: 
   Before running the code, you **must** update the `head_node_ip` in the configuration files to point to your Ray head node. We have replaced the sensitive IPs with `YOUR_HEAD_NODE_IP`.
   
   Update the following files:
   - `Resnet/config.toml`
   - `Bert/config.toml`

## Usage

Each model type has its own directory with a `main.py` entry point and a `config.toml` file for hyperparameter tuning.

### Running ResNet
```bash
cd Resnet
python main.py
```

### Running BERT
```bash
cd Bert
python main.py
```

## Configuration (`config.toml`)

You can customize the training behavior in the `config.toml` file:
- **`[general]`**: General settings like `model_type`, `head_node_ip`, and `batch_size_options`.
- **`[lora]`**: Settings for LoRA such as rank (`r`), `alpha`, and `dropout`.
- **`[scheduler]`**: Thresholds for early stopping, lag ratios, and accelerating conditions.
- **`[pbt]`**: Population Based Training specific settings like `mutation_rate`.

## Resource Allocation (`res.json`)

To define specific cluster resource allocations, you can optionally create a `res.json` file in the directory where you run `main.py` (e.g., `Resnet/res.json` or `Bert/res.json`). If this file is not found, the script will default to an empty allocation (`{"CPU": {}, "GPU": {}}`).

Example `res.json` structure:
```json
{
  "CPU": {
    "192.168.1.10": 4,
    "192.168.1.11": 8
  },
  "GPU": {
    "192.168.1.10": 1,
    "192.168.1.11": 2
  }
}
```

## Note on Ignored Files
Logs (`*.log`, `*.err`), cache files, and sensitive result JSONs (`res.json`) are ignored by Git to keep the repository clean and secure.

## License

This project is licensed under the [MIT License](LICENSE).
