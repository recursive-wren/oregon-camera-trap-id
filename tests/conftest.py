"""Make scripts/ importable so the script-entry tests can exercise their helpers and main().

scripts/ is a directory of entry points, not an installed package, so it is not on the import
path by default. The robustness tests for the export/embed scripts need to call into them, so add
it here. The script module names (export_crops, extract_embeddings, ...) do not collide with the
package or any dependency.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
