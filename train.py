import argparse
from gdres.config import load_config
from gdres.training import train


def main():
    parser = argparse.ArgumentParser(description="Train the complete GDReS model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="Output directory of preprocess.py")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=None, help="Shared seed; must match preprocess.py (inherited when omitted)")
    args = parser.parse_args()
    train(load_config(args.config), args.data, args.output, args.seed)


if __name__ == "__main__":
    main()
