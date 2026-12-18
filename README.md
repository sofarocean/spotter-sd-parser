# Spotter SD Card Data Parser

An open-source tool for concatenating and parsing SD card data from Spotters.

## Purpose

For efficiency, Spotter stores wave spectra, mean location and
displacement data on the SD card across multiple files. In order to
access the data for post processing it is convenient to first
recombine each data type in a single file.

This module contains functions to process Spotter output files containing
spectra, mean location and displacement information, and concatenate all
files pertaining to a specific data type (e.g. displacements) into a single
comma delimited (CSV) file. For example, all displacement information
(contained in `????_FLT.CSV`) is combined as:

       (input)                                (output)
    0010_FLT.CSV  -|
    0011_FLT.CSV   |      running script
    0012_FLT.CSV   |           ==== >       displacement.CSV
    ............   |
    000N_FLT.CSV  -|

and similarly for spectral ( `xxxx_SPC.CSV` => `Szz.csv`) and location
(`xxxx_LOC.CSV` => `location.csv`) files. Further, after all spectral files have
been combined. Bulk parameters (significant wave height, peak period, etc.) are calculated from the spectral files,
and stored seperately in `bulkparameters.csv`

NOTE: the original data files will remain unchanged.

## Installation

This script requires Python and some Python packages in order to run. See `pyproject.toml`
for the most up-to-date list of runtime and development (testing and formatting)
dependencies.

- To install the package in a Python virtual environment, run

  `pip install .`
  
  from within the `spotter-sd-parser` source directory. Install with `pip -e` if doing
  development.

- To install only dependencies into the environment, run

  `pip install --only-deps .`

- Development (test and linting/formatting) dependencies can be installed with:

  `pip install --group dev`
  
- To install the package as a command-line tool runnable from anywhere, look into
  `uv tool` or `pipx`. These both basically do the following:
  
  - Create a Python virtual environment.
  - Install the package and its dependencies in the virtual environment.
  - Create a script in some directory in the user's `PATH` (e.g. `~/.local/bin` or
    `%USERPROFILE%\.local\bin`) that runs the script using the virtual environment.

- To add this tool as a dependency for another project, it can be added to the
  `project.dependencies` section of that project's `pyproject.toml` file like this:
  
  ```toml
  [project]
  dependencies = {
    "spotter-sd-parser @ git+https://github.com/sofarocean/spotter-sd-parser.git"
  }
  ```
  
  ...or simply copy `sd_file_parser.py` to that project and `pandas`, `numpy`, and `scipy`
  to its dependencies.

## Usage

The SD card parsing scripts can be called either from the command line or from within a python instance (either from the terminal or from an IDE, such as pycharm or VSCode). To run from the command line, open a terminal window, navigate to the directory which hosts the SD card parsing script, and run

       python3 sd_file_parser.py 'path_to_SD_card_data'.

To run the SD card file parser from within a python instance in your terminal or from an IDE, you will need to import the module before running the primary function:

      from sd_file_parser import parse_spotter_files
      output_dir = parse_spotter_files('path_to_SD_card_data')

## Optional arguments

The SD file parsing script only requires the path to the directory containing the raw SD card files. However, there are several optional input arguments:

        --output_path: Output directory (default: input_path/processed)
        --format: Output file format -- CSV, numpy, or matlab (default: CSV)
        --spectra: Spectra to process (e.g., Szz, all, or list) (default: all)

## Output

After completion, the following files will have been created in the working
directory:

        FILE              :: DESCRIPTION
        ------------------------------------------------------------------------
        Szz.csv           :: Variance density spectra of vertical displacement [meter * meter / Hz]
        Sxx.csv           :: Variance density spectra of eastward displacement [meter * meter / Hz]
        Syy.csv           :: Variance density spectra of northward displacement [meter * meter / Hz]
        Qxz.csv           :: Quad-spectrum between vertical and eastward displacement [meter * meter / Hz]
        Qyz.csv           :: Quad-spectrum between vertical and northward displacement [meter * meter / Hz]
        Cxy.csv           :: Co-spectrum between northward and eastward displacement [meter * meter / Hz]
        a1.csv            :: First order cosine coefficient [ - ]
        b1.csv            :: First order sine coefficient   [ - ]
        a2.csv            :: Second order cosine coefficient  [ - ]
        b2.csv            :: Second order sine coefficient  [ - ]
        location.csv      :: Average location (lowpass filtered instantaneous
                             location) in terms of latitude and longitude
                             (decimal degrees)
        displacement.csv  :: Instantaneous displacement from mean location
                             along north, east and vertical directions(in meter)
        bulkparameters    :: Bulk wave parameters (Significant wave height, peak peariod, etc.)

Data is stored as comma delimited file, where each new line corresponds to
a new datapoint in time, and the individual columns contain different data
entries (time, latitude, longitude etc.).

The spectra files start at the first line with a header line and each
subsequent line contains the wave spectrum calculated at the indicated time

     HEADER:   year,month,day,hour,min,sec,milisec,dof , 0.0 , f(1) , f(2) , .... , (nf-1) * df
               2017,11   ,10 ,5   ,3  ,1  ,300     ,30 , E(0), E(1) , E(2) , .... , E(nf-1)
               2017,11   ,10 ,5   ,33 ,1  ,300     ,30 , E(0), E(1) , E(2) , .... , E(nf-1)
                |    |    |   |    |   |   |        |    |    |       |     |
               2017,12   ,20 ,0   ,6  ,1  ,300     ,30 , E(0), E(1) , E(2) , .... , E(nf-1)

The first columns indicate the time (year, month etc.) and dof is the
degrees of freedom (dof) used to calculate the spectra. After
the degrees of freedom, each subsequent entry corresponds to the variance
density at the frequency indicated by the header line (E0 is the energy in
the mean, E1 at the first frequency f1 etc). The Spotter records
at an equidistant spectral resolution of df=0.009765625 and there are
nf=128 spectral entries, given by f(j) = df * j (with 0<=j<128). Frequencies are
in Hertz, and spectral entries are given in squared meters per Hz (m^2/Hz) or
are dimensionless (for the directional moments a1,a2,b1,b2).

The bulk parameter (bulkparameters.csv) file starts with a header line and subsequent lines contain the bulk
parameters calculated at the indicated time:

    HEADER:    # year , month , day, hour ,min, sec, milisec , Significant Wave Height, Mean Period, Peak Period, Mean Direction, Peak Direction, Mean Spreading, Peak Spreading
               2017,11   ,10 ,5   ,3  ,1  ,300     ,30 , Hs , Tm01, Tp, Dir, PDir, Spr, PSpr
               2017,11   ,10 ,5   ,33 ,1  ,300     ,30 , Hs , Tm01, Tp, Dir, PDir, Spr, PSpr
                |    |    |   |    |   |   |        |     | ,   | , | , |  , |   , |  , |
               2017,12   ,20 ,0   ,6  ,1  ,300     ,30 , Hs , Tm01, Tp, Dir, PDir, Spr, PSpr

For the definitions used to calculate the bulk parameters from the variance density spectra,
and a short description please refer to:
<https://content.sofarocean.com/hubfs/Spotter%20product%20documentation%20page/wave-parameter-definitions.pdf>

## History of major updates

    Author   | Date      | Firmware Version | Script updates
    -----------------------------------------------------------------------
    P.B.Smit | Feb, 2018 | 1.4.2            | firmware SHA verification
    P.B.Smit | May, 2018 | 1.5.1            | Included IIR phase correction
    P.B.Smit | June, 2019| 1.7.0            | Bulk parameter output
    P.B.Smit | Oct, 2019 | 1.8.0            | SST Spotter update
    various  | Dec, 2021 | 1.8.0+, 2.0.0+   | Spotter v3 update

## Contributing

We encourage a standard [GitHub flow](https://docs.github.com/en/get-started/quickstart/github-flow):  please create a branch, and submit a pull request when ready.  Thanks in advance.

## Testing

We are (at the time of this writing) beginning to write and collect unit tests in tests/

You can use `pytest` for running tests with coverage:

`% pytest --cov=spotter_sd_parser tests/`

## License

Apache 2.0.  See [LICENSE](../main/LICENSE)
