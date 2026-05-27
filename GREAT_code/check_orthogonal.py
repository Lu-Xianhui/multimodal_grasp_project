#!/usr/bin/env python3
import xml.etree.ElementTree as ET
import re
import sys

def main():
    svg_file = sys.argv[1] if len(sys.argv) > 1 else 'GREAT_flowchart_refined_v3.svg'
    try:
        tree = ET.parse(svg_file)
        root = tree.getroot()
    except ET.ParseError:
        # Fallback: parse as string
        with open(svg_file, 'r') as f:
            content = f.read()
        # Extract all path elements with d attribute
        paths = re.findall(r'<path[^>]*d="([^"]*)"', content)
        edge_paths = [d for d in paths if not d.startswith('my-svg') and not d.startswith('M 0')]
        print(f"Found {len(edge_paths)} potential edge paths")
        for d in edge_paths[:10]:
            print(f"  {d}")
            # Check if contains curve commands
            if 'C' in d or 'Q' in d or 'S' in d:
                print("    Contains Bezier curves")
            else:
                print("    Possibly straight lines")
        # Also look for g elements with class edgePath
        edge_g = re.findall(r'<g[^>]*class="[^"]*edgePath[^"]*"[^>]*>', content)
        print(f"Found {len(edge_g)} edgePath groups")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()