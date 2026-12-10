"""Project-specific computed columns.

Each column lists what it reads: "table.column" for a column, "table" for just a table's
index, or the name of a setting such as "year". mazsim recomputes the column only when one of
those reads changes, or when its cache_scope ends. The function gets each table it reads, by
parameter name, as a DataFrame holding the columns it asked for.
"""
from mazsim import sim
import pandas as pd


#----------------------------------------------------------------------------------------
# Custom block variables
#----------------------------------------------------------------------------------------

@sim.column('blocks', 'vacant_housing_units',
            reads=['blocks.total_housing_units', 'households.maz_id'])
def vacant_housing_units(blocks, households):
    return blocks.total_housing_units.sub(
        households.maz_id.value_counts(), fill_value=0)

# household lcm capacity variable
@sim.column("blocks", "housing_unit_capacity", reads=["block_capacity.housing_unit_capacity"],
            cache_scope="forever")
def housing_unit_capacity(blocks, block_capacity):
    return block_capacity.housing_unit_capacity.reindex(blocks.index).fillna(0).astype("int32")

# housing unit lcm capacity variable
@sim.column('blocks', 'vacant_hu_spaces',
            reads=['blocks.housing_unit_capacity', 'housing_units.maz_id'])
def vacant_hu_spaces(blocks, housing_units):
    return blocks.housing_unit_capacity.sub(
        housing_units.maz_id.value_counts(), fill_value=0).clip(lower=0)

@sim.column("blocks", "job_capacity", reads=["block_capacity.job_capacity"], cache_scope="forever")
def job_capacity(blocks, block_capacity):
    return block_capacity.job_capacity.reindex(blocks.index).fillna(0).astype("int32")

# job lcm capacity variable
@sim.column('blocks', 'vacant_job_spaces', reads=['blocks.job_capacity', 'jobs.maz_id'])
def vacant_job_spaces(blocks, jobs):
    return blocks.job_capacity.sub(
        jobs.maz_id.value_counts(), fill_value=0).clip(lower=0)


TRANSIT_AREA_TRACTS = [
    153053060200,
    153053061100,
    153053061200,
    153053061300,
    153053061400,
    153053061501,
    153053061502,
    153053061601,
    153053061602,
    153053061700,
    153053940002
]

@sim.column("blocks", "transit_area", reads=["blocks.tract_id"], cache_scope="forever")
def transit_area(blocks):
    return blocks["tract_id"].isin(TRANSIT_AREA_TRACTS).astype("int32")

#----------------------------------------------------------------------------------------
# Custom household variables
#----------------------------------------------------------------------------------------

@sim.column("households", "income_quartile", reads=["households.income"], cache_scope="iteration")
def income_quartile(households):
    return pd.qcut(households.income, 4, labels=False) + 1

@sim.column("households", "cars_per_adult", reads=["households.cars", "households.adults"])
def cars_per_adult(households):
    return households.cars.div(households.adults).fillna(0)


#----------------------------------------------------------------------------------------
# Custom housing unit variables
#----------------------------------------------------------------------------------------

@sim.column("housing_units", "built_after_2010", reads=["housing_units.year_built"],
            cache_scope="iteration")
def built_after_2010(housing_units):
    return (housing_units.year_built >= 2010).astype("int8")

@sim.column("housing_units", "built_prev_10_years", reads=["housing_units.year_built", "year"],
            cache_scope="iteration")
def built_prev_10_years(housing_units, year):
    return (housing_units.year_built >= year - 10).astype("int8")

@sim.column("housing_units", "sf", reads=["housing_units.unit_type_id"], cache_scope="iteration")
def sf(housing_units):
    return housing_units.unit_type_id.isin([1])

@sim.column("housing_units", "middle", reads=["housing_units.unit_type_id"], cache_scope="iteration")
def middle(housing_units):
    return housing_units.unit_type_id.isin([2])

@sim.column("housing_units", "mf", reads=["housing_units.unit_type_id"], cache_scope="iteration")
def mf(housing_units):
    return housing_units.unit_type_id.isin([3])

@sim.column("housing_units", "sf_built_prev_10_years",
            reads=["housing_units.sf", "housing_units.built_prev_10_years"], cache_scope="iteration")
def sf_built_prev_10_years(housing_units):
    return (housing_units.sf & housing_units.built_prev_10_years.astype(bool)).astype("int8")

@sim.column("housing_units", "middle_built_prev_10_years",
            reads=["housing_units.middle", "housing_units.built_prev_10_years"], cache_scope="iteration")
def middle_built_prev_10_years(housing_units):
    return (housing_units.middle & housing_units.built_prev_10_years.astype(bool)).astype("int8")

@sim.column("housing_units", "mf_built_prev_10_years",
            reads=["housing_units.mf", "housing_units.built_prev_10_years"], cache_scope="iteration")
def mf_built_prev_10_years(housing_units):
    return (housing_units.mf & housing_units.built_prev_10_years.astype(bool)).astype("int8")

#----------------------------------------------------------------------------------------
# Custom job variables
#----------------------------------------------------------------------------------------

# Maps 2-digit NAICS sector_id to an aggregated sector category for the jobs.aggr_sector_id column.
aggr_sector_map = {
  11: 1,  # Agriculture, Forestry, Fishing and Hunting
  21: 1,  # Mining, Quarrying, and Oil and Gas Extraction
  22: 1,  # Utilities
  23: 1,  # Construction
  3133: 2,  # Manufacturing
  42: 2,  # Wholesale Trade
  4445: 3,  # Retail Trade
  4849: 2,  # Transportation and Warehousing
  51: 4,  # Information
  52: 4,  # Finance and Insurance
  53: 4,  # Real Estate and Rental and Leasing
  54: 4,  # Professional, Scientific, and Technical Services
  55: 4,  # Management of Companies and Enterprises
  56: 4,  # Administrative and Support and Waste Management and Remediation Services
  61: 5,  # Educational Services
  62: 5,  # Health Care and Social Assistance
  71: 3,  # Arts, Entertainment, and Recreation
  72: 3,  # Accommodation and Food Services
  81: 4,  # Other Services (except Public Administration)
  98: 5,  # Government
}

@sim.column("jobs", "aggr_sector_id", reads=["jobs.sector_id"], cache_scope="iteration")
def aggr_sector_id(jobs):
    return jobs.sector_id.map(aggr_sector_map)

#----------------------------------------------------------------------------------------
# Custom person variables
#----------------------------------------------------------------------------------------

@sim.column("persons", "worker_aggr_sector", reads=["persons.industry"], cache_scope="iteration")
def worker_aggr_sector(persons):
    return persons.industry.map(aggr_sector_map)


# Maps 2-digit SOC occupational codes (XX-0000) to an aggregated occupation category
# for the persons.worker_aggr_occ column.
#   1 = Management, business, and financial
#   2 = Professional and technical
#   3 = Service
#   4 = Sales and office
#   5 = Natural resources, construction, and maintenance
#   6 = Production and transportation
aggr_occ_map = {
  11: 1,  # Management
  13: 1,  # Business and Financial Operations
  15: 2,  # Computer and Mathematical
  17: 2,  # Architecture and Engineering
  19: 2,  # Life, Physical, and Social Science
  21: 2,  # Community and Social Service
  23: 2,  # Legal
  25: 2,  # Educational Instruction and Library
  29: 2,  # Healthcare Practitioners and Technical
  31: 3,  # Healthcare Support
  33: 3,  # Protective Service
  35: 3,  # Food Preparation and Serving Related
  37: 3,  # Building and Grounds Cleaning and Maintenance
  39: 3,  # Personal Care and Service
  41: 4,  # Sales and Related
  43: 4,  # Office and Administrative Support
  45: 5,  # Farming, Fishing, and Forestry
  47: 5,  # Construction and Extraction
  49: 5,  # Installation, Maintenance, and Repair
  51: 6,  # Production
  53: 6,  # Transportation and Material Moving
}


@sim.column("persons", "worker_aggr_occ", reads=["persons.occupation"], cache_scope="iteration")
def worker_aggr_occ(persons):
    return persons.occupation.map(aggr_occ_map)