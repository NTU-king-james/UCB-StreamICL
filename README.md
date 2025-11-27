## Resources
- 📄 Paper: [Link](https://drive.google.com/file/d/1p2tgtymk0-2ctq0i74KD4henB227SHFc/view?usp=sharing)
- 🎥 Video: [YouTube](https://youtu.be/h6G8RKzRft0?si=NM6_AJNx6Nj6pyY8)

# Can LLM learn with incoming streams of questions?

## This repo is base on the repository [StreamBench](https://github.com/stream-bench/StreamBench)

**(New Feature)** Run with `wandb` to visualize the performance curves during streaming! See the corresponding [section](#recommended-use-weights--biases-to-track-your-experiments) for how to use it.

![Figure 0](./assets/streambench_setting.png)

## Step 1: Setup Environment

Ensure you have Python 3.10 or above installed on your system. You can check your Python version by running:

```
python --version
$ Python 3.10.12
```

If you need to update Python, visit the [official Python website](https://www.python.org/downloads/).

Next, it's recommended to create a virtual environment:

```
python3 -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

Then, install the required packages:

```
pip install -r requirements.txt 
```
The packages we use have written in requirements.txt, which is added with numpy and huggingface-hub on original requirements.txt.

## Step 2: Setup Dataset

Run the following command to set up the necessary datasets:

```
python3 setup_data.py
```

This script will download and prepare all required data for the project. Ensure you have a stable internet connection and sufficient disk space.

## Step 3: Reproduce
```
python3 -m main --bench_name classification_public  --device cuda:0 --output_path "./ddxplus_ouput.csv" --use_8bit
```
to get score 79.99%.
```
python3 -m main --bench_name sql_generation_public  --device cuda:0 --output_path "./bird_ouput.csv" --use_8bit
```
to get score 33.31%.


