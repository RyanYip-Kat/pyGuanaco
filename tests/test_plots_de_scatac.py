import plots_de_scatac


def test_plots_de_scatac_parser_keeps_legacy_and_unified_options():
    args = plots_de_scatac.build_parser().parse_args(
        [
            "--input",
            "atac.h5ad",
            "--output-dir",
            "outputs/atac",
            "--h5ad-output",
            "outputs/atac/final.h5ad",
            "--groupby",
            "Clusters",
            "--top-n-markers",
            "6",
            "--max-cells",
            "25",
            "--include-fragment-plots",
            "--rna-input",
            "rna.h5ad",
            "--skip-integration",
        ]
    )

    assert str(args.input) == "atac.h5ad"
    assert str(args.output_dir) == "outputs/atac"
    assert str(args.h5ad_output) == "outputs/atac/final.h5ad"
    assert args.groupby == "Clusters"
    assert args.top_n_markers == 6
    assert args.max_cells == 25
    assert args.include_fragment_plots is True
    assert str(args.rna_input) == "rna.h5ad"
    assert args.skip_integration is True
