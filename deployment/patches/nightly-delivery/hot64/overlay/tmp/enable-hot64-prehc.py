"""Apply the hot64-only opt-in after the stock launcher sanitizes its env."""
from pathlib import Path

path = Path("/opt/dsv4/serve.sh")
source = path.read_text()
anchor = '    export XMD_DSV4_MTP_STASH_ALIAS=1\nfi\n'
assert source.count(anchor) == 1
source = source.replace(anchor, '''    export XMD_DSV4_MTP_STASH_ALIAS=1
fi
if [[ $profile == hot64 && ${XMD_HOT64_PREHC_ALIAS:-0} == 1 ]]; then
    export XMD_DSV4_MTP_STASH_ALIAS=1
fi
''')
path.write_text(source)
