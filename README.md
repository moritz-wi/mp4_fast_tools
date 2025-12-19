# description
This tool exports images from mp4 (quickly). Please note that currently only i-frames are supported.

The tool takes a parquet file with the session names and frame numbers. The frame numbers will be adjusted to the closest preceeding i-frame, if the requested frame is not already an i-frame.

Use on GCP cdw after mounting the Minerva sessions with
 gcsfuse --implicit-dirs --foreground -o ro -o allow_other mbadas-prod-landing-nv-sessions-966061f /mnt/gs/
 to export images specified in table to output directory, use mp4_bulk_image_export.py

# todos
* database for storing index information for multiple users 
* select camera based on input file
* support for non-iframes
