from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ParquetOptions:
    """Options for reading and writing Parquet files.

    Parameters
    ----------
    compression_level
        Compression level for GZIP (0-9) and ZSTD. Values that are out of
        range are changed to the closest supported level. `None` is the
        default level: 3 for ZSTD and 6 for GZIP. Snappy does not have
        compression levels.
    num_rows_per_row_group
        Number of rows in a row group, if `row_groups` is not specified.
    use_arrow_metadata
        Whether to use the Arrow schema in the file, if there is one, to
        read categorical columns, durations and time zones.
    write_arrow_metadata
        Whether to write an Arrow schema to the file.
    write_data_page_version
        Data page version to write, 1 or 2.
    write_minmax_values
        Whether to write minimum and maximum values for the row groups.
    """

    compression_level: int | None = None
    num_rows_per_row_group: int = 122880
    use_arrow_metadata: bool = True
    write_arrow_metadata: bool = True
    write_data_page_version: int = 1
    write_minmax_values: bool = True

    def __post_init__(self):
        level = self.compression_level
        if level is not None and not isinstance(level, int):
            raise TypeError("`compression_level` must be an integer or None")
        if (
            not isinstance(self.num_rows_per_row_group, int)
            or self.num_rows_per_row_group < 1
        ):
            raise ValueError("`num_rows_per_row_group` must be a positive integer")
        if self.write_data_page_version not in (1, 2):
            raise ValueError("`write_data_page_version` must be 1 or 2")


def parquet_options(**kwargs) -> ParquetOptions:
    """Create a set of options, see `ParquetOptions` for the possible values."""
    return ParquetOptions(**kwargs)
