# chess-robot

Requires the stockfish package to be installed and either available on path or placed at `/usr/games/stockfish`.
Use `sudo apt install stockfish` on Ubuntu, or `sudo dnf install stockfish` on Fedora

Run a full game (both arms, moves from Stockfish) with `python chess_robot.py`.

Carrying a piece is path planned (`path_planning.py`): RRT-Connect finds a route through the other pieces (including the
captured ones in the storage slots), and a cubic spline through it, driven with a trapezoidal speed profile, gives one
continuous motion without stopping at waypoints. The approach from home and the retreat still use a fixed high travel height.
