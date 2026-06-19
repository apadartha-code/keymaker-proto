import os
import re
from setuptools import setup, find_packages

def parse_toml_dependencies():
    """Safely extracts dependencies from the pyproject.toml array."""
    dependencies = []
    if os.path.exists("pyproject.toml"):
        with open("pyproject.toml", "r", encoding="utf-8") as f:
            content = f.read()
            # Find the dependencies block inside [project]
            match = re.search(r'dependencies\s*=\s*\[(.*?)\]', content, re.DOTALL)
            if match:
                inside_brackets = match.group(1)
                # Extract individual string literals, ignoring comments
                for line in inside_brackets.splitlines():
                    line = line.split('#')[0].strip()  # Remove comments
                    # Strip quotes and commas
                    dep = line.replace('"', '').replace("'", "").replace(",", "").strip()
                    if dep:
                        dependencies.append(dep)
    return dependencies

setup(
    name="imagegame",
    version="0.1.0",
    description="A shared local utility package",
    python_requires=">=3.8",
    
    # Crucial for matching your [tool.setuptools.packages.find] config
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    
    install_requires=parse_toml_dependencies(),
    zip_safe=False,
)