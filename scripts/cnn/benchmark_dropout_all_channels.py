"""Run the CNN–GRU dropout benchmark with all channels muted together."""

from scripts.cnn.benchmark_dropout import main

if __name__ == "__main__":
    main(all_channels=True)
