from pathlib import Path

NAME = 'Fabrica Insularum'
TAGLINE = 'Every map a new world'
VERSION = (Path(__file__).resolve().parents[2] / 'VERSION').read_text(encoding='utf-8').strip()
