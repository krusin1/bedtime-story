import argparse
import subprocess
import sys
import os
import time
from pathlib import Path
def run_command(command, description):
    print(f"\n🔄 {description}...")
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        if result.stdout:
            print(f"Output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed")
        print(f"Error: {e.stderr}")
        return False
def check_python_version():
    if sys.version_info < (3, 9):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version {sys.version.split()[0]} is compatible")
    return True
def install_dependencies():
    print("\n📦 Installing dependencies...")
    if run_command("uv --version", "Checking for uv package manager"):
        return run_command("uv pip install -e .", "Installing dependencies with uv")
    else:
        return run_command("pip install -e .", "Installing dependencies with pip")
def check_data_files():
    print("\n📁 Checking for dream data files...")
    required_files = [
        "dreams_bird_posts.json",
        "dreams_cat_posts.json", 
        "dreams_dog_posts.json",
        "dreams_snake_posts.json",
        "dreams_elephant_posts.json",
        "dreams_flower_posts.json",
        "dreams_rabbit_posts.json",
        "dreams_horse_posts.json",
        "dreams_fish_posts.json",
        "dreams_deer_posts.json"
    ]
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
    if missing_files:
        print(f"❌ Missing data files: {missing_files}")
        print("Please ensure all dream data JSON files are present in the current directory")
        return False
    print(f"✅ Found {len(required_files) - len(missing_files)}/{len(required_files)} data files")
    return True
def train_model():
    print("\n🤖 Training the dream generation model...")
    if not Path("dream_generator.py").exists():
        print("❌ dream_generator.py not found")
        return False
    return run_command(
        "python dream_generator.py --train --epochs 2 --batch-size 2", 
        "Training dream generation model"
    )
def start_server():
    print("\n🚀 Starting the dream generation server...")
    if not Path("dream_api_server.py").exists():
        print("❌ dream_api_server.py not found")
        return False
    print("🌐 Starting server on http://localhost:5000")
    print("📱 Open the URL in your browser to start generating dreams!")
    print("🛑 Press Ctrl+C to stop the server")
    try:
        subprocess.run("python dream_api_server.py", shell=True, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Server failed to start: {e}")
        return False
def main():
    parser = argparse.ArgumentParser(description="Setup and run the AI Dream Generator")
    parser.add_argument("--setup", action="store_true", help="Install dependencies")
    parser.add_argument("--train", action="store_true", help="Train the AI model")
    parser.add_argument("--serve", action="store_true", help="Start the server")
    parser.add_argument("--all", action="store_true", help="Do everything (setup + train + serve)")
    parser.add_argument("--check", action="store_true", help="Check system requirements")
    args = parser.parse_args()
    print("🌟 AI Dream Generator Setup and Run Script")
    print("=" * 50)
    if not check_python_version():
        return 1
    if not check_data_files():
        return 1
    if args.check or args.all or args.setup or args.train or args.serve:
        pass
    else:
        parser.print_help()
        return 0
    success = True
    if args.setup or args.all:
        if not install_dependencies():
            success = False
    if (args.train or args.all) and success:
        if not train_model():
            success = False
    if (args.serve or args.all) and success:
        if not start_server():
            success = False
    if success:
        print("\n🎉 All operations completed successfully!")
        return 0
    else:
        print("\n❌ Some operations failed. Please check the error messages above.")
        return 1
if __name__ == "__main__":
    sys.exit(main())