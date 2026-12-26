"""Include prebuilt Studio files in the Server wheel."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class StudioAssets(BuildHookInterface):
    def initialize(self, version, build_data):
        dist = Path(self.root).parent / "studio" / "dist"
        if (dist / "index.html").is_file():
            build_data["force_include"][str(dist)] = "tributo_server/static"
