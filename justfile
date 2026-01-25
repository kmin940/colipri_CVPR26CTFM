default:
    @just --list

build:
	rm -rf dist/
	uv build

publish:
	uv publish

push:
	git push --tags
	git push
