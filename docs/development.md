# macOS app and development

## macOS menu-bar app

It starts the server, shows its status and opens the chat. You need a Mac with Apple silicon, macOS 14 and the Xcode command line tools.

```bash
./macos/build.sh
open build/Waypost.app
```

To start the server without building anything, double-click `waypost-server.command` in Finder.

## Tests

```bash
pip install -e '.[dev]'
python -m pytest -q
```

Tests replace providers with fakes and spend no quota.

What the tests cover: [reference](reference.md#tests). Optional packages: [installing extras](reference.md#installing-extras).
