# Data acquisition and provenance

## Austin Police Department Crime Reports

Use the full Crime Reports table. Open the city's data page, choose **Export**, select **CSV**, and place the unfiltered export in the project root as **Crime_Reports_20261203.csv**. To reproduce the published numeric results, use the exact archived extract identified below. A fresh download can vary because APD revises incident records. [City of Austin Crime Reports](https://data.austintexas.gov/Public-Safety/Crime-Reports/fdj4-gpfu) · [Data.gov catalog entry](https://catalog.data.gov/dataset/crime-reports)

| Archived extract property | Value |
| --- | --- |
| Filename | Crime_Reports_20261203.csv |
| SHA-256 | ead3d7468e226fe900b30a88d3f7a076baf7f1cbaed3c8c4f4a39212bfaaaf8d |
| Size | 532,944,570 bytes |
| Shape | 2,689,561 incident rows × 19 columns |
| Parsed occurrence dates | January 1, 2003 through November 28, 2026 |
| Study occurrence dates | January 1, 2003 through June 30, 2024 |

The filename suggests a December 2026 extraction. The exact publication timestamp and the historical state of individual records are unverified. The exported category reflects the reported incident record. An incident may have additional offenses. Source fields used include Incident Number, Occurred Date, Occurred Date Time, Report Date, Category Description, Highest Offense Description, Highest Offense Code and Census Block Group. GEOIDs remain strings.

Check the downloaded hash before executing the modeling pipeline. A new export with a different hash is a new replication dataset. Preserve the archived outputs by running it in a separate copy of the project.

## U.S. Census Bureau TIGER/Line geography

Create **data/geography/** and save the four exact ZIP filenames below. Leave the archives zipped. The 2010 and 2020 files are needed to reproduce the vintage comparison. The weekly model panel uses only the 2020 archives. Texas Austin place GEOID is 4805000.

| Reference | Download | SHA-256 |
| --- | --- | --- |
| 2010 Texas block groups | [tl_2010_48_bg10.zip](https://www2.census.gov/geo/tiger/TIGER2010/BG/2010/tl_2010_48_bg10.zip) | 9aa8d5f26651fd45e3d04766bfd0077fd29444fae67661a1f82a693e901bab1d |
| 2010 Texas places | [tl_2010_48_place10.zip](https://www2.census.gov/geo/tiger/TIGER2010/PLACE/2010/tl_2010_48_place10.zip) | f6a05009163b8d8515cb5e37b9f15486c9c64f082fe1d28298a7dab62eecbd2e |
| 2020 Texas block groups | [tl_2020_48_bg.zip](https://www2.census.gov/geo/tiger/TIGER2020/BG/tl_2020_48_bg.zip) | c41e2e1da261d381fe87385640afc1230cbc7fb17e9e1d2a585c2e642ae23acb |
| 2020 Texas places | [tl_2020_48_place.zip](https://www2.census.gov/geo/tiger/TIGER2020/PLACE/tl_2020_48_place.zip) | 52dd19aef521cac977c3093d68267e4b1128448f002938a225550e84cd14ff6b |

The publication excludes the APD CSV and the downloaded Census archives. See the [reproduction guide](../reports/reproduction.md) for local paths, commands and output directories.
