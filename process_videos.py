import argparse
import os
import random
import string
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple


VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".3gp",
    ".wmv",
}

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def is_video(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in VIDEO_EXTS


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS


def generate_unique_name(existing_stems: set[str], length: int = 12) -> str:
    # a-z0-9 only; avoid special chars; ensure uniqueness in stems
    alphabet = string.ascii_lowercase + string.digits
    while True:
        name = "".join(random.choice(alphabet) for _ in range(length))
        if name not in existing_stems:
            existing_stems.add(name)
            return name


def rename_videos(folder: Path) -> List[Tuple[Path, Path]]:
    """Rename videos to random lowercase alnum names; keep extensions.

    Returns list of (old_path, new_path).
    """
    videos = [p for p in folder.iterdir() if is_video(p)]
    existing_stems: set[str] = {p.stem for p in folder.iterdir() if p.is_file()}

    renames: List[Tuple[Path, Path]] = []
    for vid in videos:
        new_stem = generate_unique_name(existing_stems)
        new_path = vid.with_name(new_stem + vid.suffix)
        renames.append((vid, new_path))

    # Perform renames; avoid overwriting by renaming to temp if needed (rare)
    for old, new in renames:
        if new.exists():
            # Shouldn't happen due to unique generation, but guard anyway
            raise FileExistsError(f"Target exists: {new}")
        old.rename(new)

    return renames


def have_ffmpeg() -> bool:
    from shutil import which

    return which("ffmpeg") is not None


def extract_first_frame_ffmpeg(video: Path, image: Path, image_format: str) -> None:
    image = image.with_suffix("." + ("jpg" if image_format == "jpeg" else "png"))
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-frames:v",
        "1",
    ]
    if image.suffix.lower() == ".jpg":
        cmd += ["-q:v", "2"]
    cmd.append(str(image))
    subprocess.run(cmd, check=True)


def extract_first_frame_cv2(video: Path, image: Path, image_format: str) -> None:
    image = image.with_suffix("." + ("jpg" if image_format == "jpeg" else "png"))
    try:
        import cv2  # type: ignore
    except Exception as e:  # noqa: F841
        raise RuntimeError("OpenCV not available and ffmpeg not found.")
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame from {video}")
    if image.suffix.lower() == ".jpg":
        cv2.imwrite(str(image), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    else:
        cv2.imwrite(str(image), frame)


def extract_first_frames(videos: Iterable[Path], image_format: str) -> List[Path]:
    created: List[Path] = []
    use_ffmpeg = have_ffmpeg()
    for v in videos:
        img = v.with_suffix("." + ("jpg" if image_format == "jpeg" else "png"))
        if use_ffmpeg:
            extract_first_frame_ffmpeg(v, img, image_format)
        else:
            extract_first_frame_cv2(v, img, image_format)
        created.append(img)
    return created


def run_caption_script(script_path: Path, images_dir: Path) -> int:
    # If it's a .sh, run via bash for portability
    if script_path.suffix == ".sh":
        cmd = ["bash", str(script_path), str(images_dir)]
    else:
        cmd = [str(script_path), str(images_dir)]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        cwd=script_path.parent if script_path.parent.exists() else None,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
    finally:
        return process.wait()


def cleanup(created_images: Iterable[Path], folder: Path) -> None:
    # Remove the created images
    for img in created_images:
        try:
            if img.exists():
                img.unlink()
        except Exception as e:
            print(f"[warn] Failed to remove {img}: {e}")

    # Remove any .wdcaption files in the folder (non-recursive)
    for p in folder.iterdir():
        if p.is_file() and p.suffix == ".wdcaption":
            try:
                p.unlink()
            except Exception as e:
                print(f"[warn] Failed to remove {p}: {e}")


def extract_random_frame_ffmpeg(video: Path, image: Path) -> None:
    """Extract a random frame from video using ffmpeg."""
    # First get video duration to pick a random timestamp
    duration_cmd = [
        "ffprobe",
        "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(video)
    ]
    
    try:
        duration_output = subprocess.run(duration_cmd, capture_output=True, text=True, check=True)
        duration = float(duration_output.stdout.strip())
        
        # Pick random timestamp (skip first and last 5% to avoid black frames)
        random_time = random.uniform(duration * 0.05, duration * 0.95)
        
        # Extract frame at random timestamp
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", str(random_time),
            "-i", str(video),
            "-frames:v", "1",
            "-q:v", "2",
            str(image)
        ]
        subprocess.run(cmd, check=True)
        
    except (subprocess.CalledProcessError, ValueError):
        # Fallback to first frame if duration detection fails
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(video),
            "-frames:v", "1",
            "-q:v", "2",
            str(image)
        ]
        subprocess.run(cmd, check=True)


def create_prompt_file(folder: Path) -> None:
    """Create prompt.txt file in parent directory with random txt content and extracted frame from matching video."""
    try:
        # Find all .txt files in the folder
        txt_files = [p for p in folder.iterdir() if p.is_file() and p.suffix == ".txt"]
        if not txt_files:
            print("[warn] No .txt files found in folder, skipping prompt.txt creation")
            return
        
        # Pick random txt file and read its content
        random_txt = random.choice(txt_files)
        txt_content = random_txt.read_text(encoding='utf-8').strip()
        
        # Find video with the same stem (name without extension)
        txt_stem = random_txt.stem
        matching_video = None
        
        # Look for video with same stem
        for video_file in folder.iterdir():
            if is_video(video_file) and video_file.stem == txt_stem:
                matching_video = video_file
                break
        
        if not matching_video:
            print(f"[warn] No matching video found for {random_txt.name}, skipping prompt.txt creation")
            return
        
        # Go to parent directory
        parent_dir = folder.parent
        
        # Create image path in parent directory
        image_name = f"sample_frame_{random.randint(1000, 9999)}.jpg"
        image_path = parent_dir / image_name
        
        # Extract random frame from matching video
        print(f"[info] Extracting random frame from {matching_video.name} (matches {random_txt.name})...")
        if not have_ffmpeg():
            print("[warn] ffmpeg not available, cannot extract frame")
            return
            
        extract_random_frame_ffmpeg(matching_video, image_path)
        
        # Create prompt.txt
        prompt_file = parent_dir / "prompt.txt"
        prompt_content = f"""# prompt 1: using a prompt from dataset for easy sampling
{txt_content} --w 640 --h 480 --f 49 --d 777 --s 20 --i {image_path.absolute()}
"""
        
        # Write the prompt file
        prompt_file.write_text(prompt_content, encoding='utf-8')
        print(f"[info] Created prompt.txt in {parent_dir} using {random_txt.name} and extracted frame from {matching_video.name}")
        
    except Exception as e:
        print(f"[warn] Failed to create prompt.txt: {e}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Rename videos to random names, extract first frame images, "
            "run captioning script, then cleanup images and .wdcaption files."
        )
    )
    ap.add_argument("folder", type=Path, help="Path to folder with videos")
    ap.add_argument(
        "--image-format",
        choices=["jpeg", "png"],
        default="jpeg",
        help="Image format for extracted frames",
    )
    ap.add_argument(
        "--script",
        type=Path,
        default=Path("./run_captioning_global.sh"),
        help="Path to captioning script to execute",
    )
    ap.add_argument(
        "--recursive",
        action="store_true",
        help="Process videos in subfolders as well (default: current folder only)",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    folder: Path = args.folder
    if not folder.exists() or not folder.is_dir():
        print(f"[error] Folder not found or not a directory: {folder}")
        return 2

    # Non-recursive by default per instructions
    print(f"[step] Renaming videos in: {folder}")
    renames = rename_videos(folder)
    if not renames:
        print("[info] No videos found to process.")
        return 0

    renamed_videos = [new for _, new in renames]
    print(f"[step] Extracting first frames as {args.image_format}...")
    try:
        created_images = extract_first_frames(renamed_videos, args.image_format)
    except Exception as e:
        print(f"[error] Failed to extract frames: {e}")
        return 1

    print("[step] Running captioning script...")
    rc = run_caption_script(args.script, folder)
    if rc != 0:
        print(f"[error] Captioning script exited with code {rc}")
    else:
        print("[done] Captioning script completed successfully.")

    print("[step] Cleaning up images and .wdcaption files...")
    cleanup(created_images, folder)

    print("[step] Creating prompt.txt file...")
    create_prompt_file(folder)

    return rc


if __name__ == "__main__":
    sys.exit(main())