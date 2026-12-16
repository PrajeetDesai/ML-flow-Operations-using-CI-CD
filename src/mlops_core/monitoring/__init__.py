"""Data and model monitoring.

* ``prediction_log``: the API's log of every prediction (no Evidently; the API image imports it).
* ``current_data``: load incoming data and check each row against the data contract.
* ``reports``: Evidently reports (data quality, feature drift, prediction drift) and their summaries.
* ``drift``: a general-purpose drift report for any two data frames.

The stage that ties them together is ``mlops_core.pipelines.monitoring`` (``scripts/run_monitoring.py``).
Evidently is slow to import, so this package does not import the modules itself.
"""
