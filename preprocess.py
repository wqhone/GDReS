import argparse
from gdres.config import load_config
from gdres.preprocessing import prepare


def main():
    parser = argparse.ArgumentParser(description="Prepare full-data GDReS inputs")
    parser.add_argument("--config", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=24, help="Shared seed for partitioning and model initialization")
    args = parser.parse_args()
    prepare(args.csv, args.output, load_config(args.config), args.seed)


if __name__ == "__main__":
    main()
