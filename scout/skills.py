"""Skill-name canonicalisation: 'Postgres', 'postgresql', 'PostgreSQL 15' -> 'PostgreSQL'.

Three layers, cheapest first:
1. a squash key (lowercase, no punctuation/spaces, trailing version numbers removed),
   so 'Power-BI', 'power bi' and 'PowerBI' collide;
2. an alias table for true synonyms that a squash cannot catch (k8s, ms excel, ...);
3. the extraction prompt already asks the model for canonical names.
"""

from __future__ import annotations

import re
from collections import Counter

# squash-key -> canonical display name
ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server", "tsql": "SQL Server",
    "mysql": "MySQL", "mongodb": "MongoDB", "mongo": "MongoDB", "nosql": "NoSQL",
    "sql": "SQL", "structuredquerylanguage": "SQL",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "msbi": "Power BI", "microsoftpowerbi": "Power BI",
    "tableau": "Tableau", "looker": "Looker", "lookerstudio": "Looker Studio", "googledatastudio": "Looker Studio",
    "python": "Python", "python3": "Python", "r": "R", "rprogramming": "R",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "react": "React", "reactjs": "React",
    "angular": "Angular", "angularjs": "Angular", "vue": "Vue.js", "vuejs": "Vue.js",
    "nextjs": "Next.js", "dotnet": ".NET", "net": ".NET", "netcore": ".NET", "aspnet": "ASP.NET",
    "csharp": "C#", "c#": "C#", "cplusplus": "C++", "cpp": "C++", "c++": "C++", "golang": "Go", "go": "Go",
    "java": "Java", "springboot": "Spring Boot", "spring": "Spring",
    "aws": "AWS", "amazonwebservices": "AWS", "gcp": "Google Cloud", "googlecloud": "Google Cloud",
    "googlecloudplatform": "Google Cloud", "azure": "Azure", "microsoftazure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker", "terraform": "Terraform",
    "cicd": "CI/CD", "ci": "CI/CD", "git": "Git", "github": "Git", "gitlab": "GitLab",
    "ml": "Machine Learning", "machinelearning": "Machine Learning", "ai": "AI", "artificialintelligence": "AI",
    "dl": "Deep Learning", "deeplearning": "Deep Learning", "nlp": "NLP", "naturallanguageprocessing": "NLP",
    "llm": "LLMs", "llms": "LLMs", "genai": "Generative AI", "generativeai": "Generative AI",
    "pyspark": "Spark", "spark": "Spark", "apachespark": "Spark", "databricks": "Databricks",
    "snowflake": "Snowflake", "bigquery": "BigQuery", "googlebigquery": "BigQuery", "redshift": "Redshift",
    "airflow": "Airflow", "apacheairflow": "Airflow", "kafka": "Kafka", "apachekafka": "Kafka", "dbt": "dbt",
    "etl": "ETL", "elt": "ETL", "datawarehousing": "Data Warehousing", "datawarehouse": "Data Warehousing",
    "pandas": "pandas", "numpy": "NumPy", "scikitlearn": "scikit-learn", "sklearn": "scikit-learn",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch", "statistics": "Statistics", "statisticalanalysis": "Statistics",
    "datavisualization": "Data Visualisation", "datavisualisation": "Data Visualisation", "dataviz": "Data Visualisation",
    "communication": "Communication", "communicationskills": "Communication",
    "stakeholdermanagement": "Stakeholder Management", "projectmanagement": "Project Management",
    "agile": "Agile", "scrum": "Scrum", "jira": "Jira", "sap": "SAP", "salesforce": "Salesforce",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "matlab": "MATLAB", "revit": "Revit",
    "linux": "Linux", "unix": "Unix", "restapi": "REST APIs", "restapis": "REST APIs", "rest": "REST APIs",
    "restfulapis": "REST APIs", "microservices": "Microservices", "graphql": "GraphQL",
    "html": "HTML", "html5": "HTML", "css": "CSS", "css3": "CSS",
}

# strips ' 15', ' 3.11', '-v14' (a separator is required so 'S3' and 'K8s' survive)
_VERSION = re.compile(r"(?:[\s\-_]+v?|\s*v)\d+(?:\.\d+)*$")


def squash(name: str) -> str:
    s = _VERSION.sub("", name.strip().lower())
    keep_plus = s.replace("c++", "cplusplus").replace("c#", "csharp")
    return re.sub(r"[^a-z0-9]", "", keep_plus)


def canonical(name: str) -> str | None:
    if not name or len(name) > 60:
        return None
    key = squash(name)
    if not key:
        return None
    return ALIASES.get(key, key)  # unknown skills fall back to their squash key


def count_skills(per_posting: dict[str, list[str]]) -> tuple[Counter, dict[str, str], dict[str, list[str]]]:
    """Count each canonical skill once per posting.

    Returns (counts, display_names, posting_ids_by_skill).
    For skills not in the alias table, the display name is the most common
    surface spelling seen across postings.
    """
    counts: Counter = Counter()
    spellings: dict[str, Counter] = {}
    ids: dict[str, list[str]] = {}
    for pid, raw_skills in per_posting.items():
        seen: set[str] = set()
        for raw in raw_skills:
            key = canonical(raw)
            if key is None or key in seen:
                continue
            seen.add(key)
            counts[key] += 1
            spellings.setdefault(key, Counter())[raw.strip()] += 1
            ids.setdefault(key, []).append(pid)
    display = {k: (k if k in ALIASES.values() else spellings[k].most_common(1)[0][0]) for k in counts}
    return counts, display, ids
