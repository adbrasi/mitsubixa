#!/bin/bash

# --- Configuration ---
# The directory where the repository will be cloned.
REPO_DIR="wd-llm-caption-cli"
# A marker file to check if the installation is already complete.
SETUP_MARKER_FILE="$REPO_DIR/.setup_complete"
# The Git repository URL.
REPO_URL="https://github.com/fireicewolf/wd-llm-caption-cli"
# --- End Configuration ---

# Exit immediately if a command exits with a non-zero status.
set -e

# --- Argument Check ---
# Check if an input directory was provided as the first argument.
if [ -z "$1" ]; then
    echo "Error: No input directory specified."
    echo "Usage: $0 /path/to/your/image/folder"
    exit 1
fi

# Get the absolute path of the input directory to avoid issues.
INPUT_DATA_PATH=$(realpath "$1")
echo "Target image directory: $INPUT_DATA_PATH"

# --- Setup Phase (only runs if the marker file is not found) ---
if [ ! -f "$SETUP_MARKER_FILE" ]; then
    echo "--- First-time setup: Marker file not found. Installing dependencies globally... ---"

    # 1. Clone the repository if it doesn't exist yet
    if [ ! -d "$REPO_DIR" ]; then
        echo "Cloning repository from $REPO_URL..."
        git clone "$REPO_URL"
    fi

    # 2. Enter the repo directory
    cd "$REPO_DIR"

    # 3. Install dependencies directly into the main Python environment
    echo "Installing dependencies... (This may take a while)"
    pip install -U pip
    pip install -U -r requirements_onnx_cu12x.txt
    pip install -U -r requirements_llm.txt
    pip install -U -r requirements_wd.txt

    # 4. Create the marker file to signify that setup is complete
    touch .setup_complete
    echo "--- Setup complete. A '.setup_complete' marker has been created. ---"
else
    echo "--- Setup marker found. Skipping installation. ---"
    # Enter the repo directory for execution
    cd "$REPO_DIR"
fi

# --- Execution Phase (always runs) ---
echo "Starting the captioning process..."

# Define the long prompt for clarity.
LLM_PROMPT='Use these tags as hints: {wd_tags}. Write one natural English sentence.Do not include in the output “A vibrant anime-style digital drawing,” “an illustration of,” “a cinematic screenshot of.” Write directly.'

# Run the Python script with all your specified arguments
# Note: You provided --run_method multiple times. The last one (--run_method queue) will be used by the program.
python caption.py \
    --data_path "$INPUT_DATA_PATH" \
    --llm_choice joy \
    --llm_qnt 8bit \
    --run_method queue \
    --recursive \
    --models_save_path "/workspace/wd-llm-caption-cli/models" \
    --wd_model_name wd-eva02-large-tagger-v3 \
    --log_level CRITICAL \
    --llm_user_prompt "$LLM_PROMPT" \
    --llm_max_tokens 180

echo "--- Captioning process finished successfully. ---"