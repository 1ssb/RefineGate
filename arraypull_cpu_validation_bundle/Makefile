.PHONY: preflight hygiene verify smoke standard full soak audit tables manifest package clean-cache

LATEST = results/$(shell cat results/LATEST)

preflight:
	python scripts/preflight.py

hygiene:
	python scripts/check_repo_hygiene.py

verify:
	python scripts/verify_bundle.py

smoke:
	./scripts/run_cpu_validation.sh smoke

standard:
	./scripts/run_cpu_validation.sh standard

full:
	./scripts/run_cpu_validation.sh full

soak:
	./scripts/run_cpu_validation.sh soak

audit:
	python scripts/audit_results.py $(LATEST)/results.json

tables:
	python scripts/export_result_tables.py $(LATEST)/results.json

manifest:
	python scripts/make_manifest.py

package: manifest verify
	python scripts/package_bundle.py

clean-cache:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
