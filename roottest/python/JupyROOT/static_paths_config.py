# Regression test for https://github.com/root-project/root/issues/24819 :
# merging ROOT's Jupyter configuration repeatedly, as Jupyter does on every
# kernel restart, used to double the list of static paths each time.
import sys

from traitlets.config.loader import Config, PyFileConfigLoader

root_config = PyFileConfigLoader(sys.argv[1]).load_config()
user_config = Config()
user_config.NotebookApp.extra_static_paths.append("user")
user_config.ServerApp.extra_static_paths.append("user")

config = Config()
config.merge(user_config)
config.merge(root_config)
for _ in range(10):
    merged = Config()
    merged.merge(config)
    merged.merge(config)

for app in ("NotebookApp", "ServerApp"):
    paths = merged[app].extra_static_paths.get_value([])
    assert len(paths) == 2 and paths[0] == "user", f"{app}: {len(paths)} paths, starting with {paths[:3]}"
