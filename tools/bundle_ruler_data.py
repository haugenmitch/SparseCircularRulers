#!/usr/bin/env python3
"""Write the ruler data bundled into the 3D solution graph page.

The bundle holds each multiplier orbit's representative (the orbit's smallest canonical ruler)
for lengths 1..max_length, as segment bytes with a 0 after each ruler, gzipped and base64
encoded. The page generates the other rulers of each orbit when it draws a length.

Usage: bundle_ruler_data.py <results_json> <max_length> <output>...
An output ending in .html gets the bundle inside its bundled-ruler-data script tag; any other
output is written with the bundle alone (mitchellhaugen.com's src/data/ruler-data.b64).
Needs the visualizations/ requirements (numpy), and a results file that records orbits.
"""
import base64
import gzip
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "visualizations"))
import ruler_data  # noqa: E402


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    results = ruler_data.load_results(sys.argv[1])
    max_length = int(sys.argv[2])
    packed = bytearray()
    for length in range(1, max_length + 1):
        result = results.lengths.get(length)
        if not result or not result.completed or not result.orbits.shape[0]:
            sys.exit(f"length {length} is unfinished or has no orbits in {sys.argv[1]}")
        for ruler in sorted(map(tuple, result.orbits.tolist())):
            packed += bytes(ruler) + b"\0"
    encoded = base64.b64encode(gzip.compress(bytes(packed), 9, mtime=0)).decode()

    for output in sys.argv[3:]:
        if output.endswith(".html"):
            with open(output) as f:
                page = f.read()
            tag = re.compile(r'(<script id="bundled-ruler-data"[^>]*>)\s*[A-Za-z0-9+/=]*\s*(</script>)')
            page, count = tag.subn(lambda m: f"{m.group(1)}{encoded}{m.group(2)}", page)
            if count != 1:
                sys.exit(f"no bundled-ruler-data script tag in {output}")
            with open(output, "w") as f:
                f.write(page)
        else:
            with open(output, "w") as f:
                f.write(encoded)
        print(f"Wrote {len(encoded) / 1024:.0f} KB of lengths 1..{max_length} to {output}")


if __name__ == "__main__":
    main()
