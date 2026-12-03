"""2028 Dem primary 'stuck on maybe' art: static by request (the title panel carries the motion). Writes a 10s still
loop of the art. (The earlier hesitant-steps version is kept as animate_art_people_steps_unused.py.)
Run from art_build/. Writes ../art_loop.mp4"""
import subprocess
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-loop', '1', '-i', 'still_1920.png', '-t', '10', '-r', '30', '-vf', 'scale=1920:1080',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', '../art_loop.mp4'], check=True)
