"""
The interleaved tree (random -> typing-only VLM -> random inside the main trees' budget): building its first phase
from an existing random tree, planning the two search phases, and checking the result. The searches themselves are
run_search.py runs; see cusi/search/interleave.py and scripts/slurm/search_interleaved.sh.

    python run_interleaved.py verify --env web --run sat_random_s0
    python run_interleaved.py prefix --env web --source_run sat_random_s0 --name sat_interleaved_s0
    python run_interleaved.py plan --env web --source_run sat_random_s0 --name sat_interleaved_s0 --phase typing
    python run_interleaved.py report --env web --source_run sat_random_s0 --name sat_interleaved_s0
"""
import click
from cusi.search.interleave import plan, prefix, report, verify


@click.group()
def main():
    pass


main.add_command(verify, name="verify")
main.add_command(prefix, name="prefix")
main.add_command(plan, name="plan")
main.add_command(report, name="report")

if __name__ == "__main__":
    main()
