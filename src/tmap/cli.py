"""Command-line interface for building HTML maps."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tmap")
    build = parser.add_subparsers(required=True).add_parser("build", help="Write an HTML map")
    build.add_argument("input", type=Path, help="CSV, NPY, Parquet or structure directory")
    build.add_argument("-o", "--output", type=Path, required=True)
    build.add_argument("--smiles", help="SMILES column in CSV (default: smiles)")
    build.add_argument("--color", help="Comma-separated columns or molecular descriptors")
    group = build.add_mutually_exclusive_group()
    group.add_argument("--embeddings", type=Path, help="Vectors in sorted structure filename order")
    group.add_argument("--alignment", type=Path, help="BLAST6/m8 hits for the structure directory")
    args = parser.parse_args(argv)
    from tmap.quick import from_embeddings, from_smiles, from_structures

    color = [v.strip() for v in args.color.split(",")] if args.color else None
    common = dict(color=color, output=args.output)
    try:
        if args.input.is_dir():
            if args.smiles:
                parser.error("--smiles requires CSV input")
            path = from_structures(
                args.input, embeddings=args.embeddings, alignment=args.alignment, **common
            )
        elif args.embeddings or args.alignment:
            parser.error("--embeddings and --alignment require a structure directory")
        elif args.input.suffix.lower() == ".csv":
            path = from_smiles(args.input, smiles=args.smiles or "smiles", **common)
        elif args.input.suffix.lower() in {".npy", ".parquet"} and not args.smiles:
            path = from_embeddings(args.input, **common)
        else:
            parser.error("Expected CSV, NPY, Parquet or a structure directory")
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(path)


if __name__ == "__main__":
    main()
