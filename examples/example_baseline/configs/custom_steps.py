from mazsim import sim


@sim.step('custom_step_example')
def custom_step_example(year):
    job_count = len(sim.get_table('jobs'))
    hh_count = len(sim.get_table('households'))
    print(f"Year: {year}, Job count: {job_count}, Household count: {hh_count}")
