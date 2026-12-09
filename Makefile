.PHONY: install test clean

install:
	poetry install

test: install
	poetry run pytest

clean:
	rm -rf dist
	rm -rf *.egg-info
	rm -f *.tar.gz
	rm -f requirements.txt
