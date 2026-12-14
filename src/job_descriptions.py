"""Job descriptions used to screen the candidate pool.

The dataset ships resumes only, so these 12 JDs were written to mirror real
postings across the six functions in the data. Each JD has:
  - level: junior / mid / senior (drives the experience band)
  - years: (min, max) preferred years of experience
    (junior 0-4, mid 3-10, senior 8-20; overlapping bands, like real postings)
  - mandatory / optional skills (canonical names from the skill vocabulary)
  - flags: resume flags a recruiter would look for in this role
  - text: free-text JD used for TF-IDF / embedding similarity

`domain` is NOT used by any scoring method. It is only used to build the
evaluation ground truth (see pipeline.py).
"""

JDS = [
    dict(id="JD01", title="Data Analyst", domain="Data Science", level="mid", years=(3, 10),
         mandatory=["SQL", "Power BI"], optional=["Python", "Pandas", "Machine Learning"],
         flags=["ml_experience_flag", "stakeholder_management_experience_flag"],
         text="We are hiring a Data Analyst to build dashboards in Power BI and write SQL queries. "
              "You will analyse business data with Python and Pandas, run statistical analysis, "
              "present insights to stakeholders and support data science and machine learning initiatives."),
    dict(id="JD02", title="ML Engineer", domain="Data Science", level="mid", years=(3, 10),
         mandatory=["Python", "Machine Learning"], optional=["TensorFlow", "NLP", "Pandas", "SQL"],
         flags=["ml_experience_flag"],
         text="ML Engineer to design, train and deploy machine learning models in Python. "
              "Experience with TensorFlow deep learning, NLP models, Pandas feature pipelines and SQL. "
              "You will own data science model delivery end to end, from experimentation to production."),
    dict(id="JD03", title="Junior Data Scientist", domain="Data Science", level="junior", years=(0, 4),
         mandatory=["Python", "Pandas"], optional=["Machine Learning", "SQL", "NLP"],
         flags=["ml_experience_flag"],
         text="Entry level Junior Data Scientist. Hands-on Python and Pandas for data cleaning, "
              "basic machine learning models, SQL and NLP text analysis. Fresh graduates in data science, "
              "statistics or mathematics with internship or project work are welcome."),
    dict(id="JD04", title="Senior Software Engineer", domain="IT", level="senior", years=(8, 20),
         mandatory=["Java", "Git"], optional=["Docker", "Kubernetes", "AWS", "SQL", "Linux"],
         flags=["management_experience_flag", "mentoring_experience_flag", "delivery_lead_experience_flag"],
         text="Senior Software Engineer to lead design and development of enterprise IT applications in Java. "
              "Strong Git workflow, Docker and Kubernetes deployments on AWS, SQL databases and Linux. "
              "You will mentor engineers, own delivery for enterprise clients and drive scalability and performance."),
    dict(id="JD05", title="Cloud / DevOps Engineer", domain="IT", level="mid", years=(3, 10),
         mandatory=["AWS", "Docker"], optional=["Kubernetes", "Linux", "Git", "Python"],
         flags=["cloud_experience_flag", "agile_scrum_experience_flag"],
         text="Cloud DevOps Engineer to build and run AWS infrastructure. Docker containers, Kubernetes "
              "orchestration, Linux administration, Git based CI/CD and Python automation scripts "
              "for IT migrations and greenfield builds."),
    dict(id="JD06", title="Junior Software Engineer", domain="IT", level="junior", years=(0, 4),
         mandatory=["Java", "SQL"], optional=["Git", "Python", "Linux"],
         flags=["agile_scrum_experience_flag"],
         text="Junior Software Engineer for our IT services team. Write Java code and SQL queries, "
              "use Git for version control, basic Python and Linux. Work in agile teams on enhancements "
              "and testing for enterprise applications."),
    dict(id="JD07", title="HR Manager", domain="HR", level="senior", years=(8, 20),
         mandatory=["Recruitment", "Employee Engagement"], optional=["HRMS", "Payroll", "HR Analytics"],
         flags=["people_management_flag", "management_experience_flag", "stakeholder_management_experience_flag"],
         text="HR Manager to lead the HR function: recruitment strategy, employee engagement programs, "
              "HRMS and payroll operations, HR analytics reporting. Manage a team of HR executives and "
              "partner with business stakeholders."),
    dict(id="JD08", title="Talent Acquisition Specialist", domain="HR", level="mid", years=(3, 10),
         mandatory=["Recruitment"], optional=["HRMS", "HR Analytics", "Employee Engagement"],
         flags=["client_facing_experience_flag", "stakeholder_management_experience_flag"],
         text="Talent Acquisition Specialist to run end-to-end recruitment and hiring for HR. Source and screen "
              "candidates, manage the HRMS / ATS pipeline, track hiring HR analytics and coordinate with "
              "hiring managers."),
    dict(id="JD09", title="Corporate Lawyer", domain="Legal", level="mid", years=(3, 10),
         mandatory=["Contract Drafting", "Due Diligence"], optional=["Legal Research", "Compliance"],
         flags=["compliance_experience_flag", "documentation_heavy_role_flag", "client_facing_experience_flag"],
         text="Corporate Lawyer for contract drafting, negotiation and due diligence on legal transactions. "
              "Strong legal research and regulatory compliance knowledge, client advisory and documentation."),
    dict(id="JD10", title="Legal Associate", domain="Legal", level="junior", years=(0, 4),
         mandatory=["Legal Research"], optional=["Contract Drafting", "Compliance", "Due Diligence"],
         flags=["compliance_experience_flag", "documentation_heavy_role_flag"],
         text="Legal Associate (entry level) to support senior lawyers with legal research, first drafts "
              "of contracts, compliance checks and due diligence documentation. LLB / LLM graduates welcome."),
    dict(id="JD11", title="Mechanical Engineer", domain="Engineering", level="mid", years=(3, 10),
         mandatory=["CAD", "SolidWorks"], optional=["Manufacturing", "Quality Control"],
         flags=["process_compliance_experience_flag"],
         text="Mechanical Engineer for product design in CAD and SolidWorks, manufacturing process support "
              "and quality control. Engineering degree with hands-on plant and design experience."),
    dict(id="JD12", title="Senior Project Manager", domain="Management", level="senior", years=(8, 20),
         mandatory=["Stakeholder Management", "Risk Management"], optional=["Agile", "Strategy"],
         flags=["project_management_experience_flag", "people_management_flag",
                "delivery_lead_experience_flag", "multi_vendor_coordination_flag"],
         text="Senior Project Manager to own delivery of large management and transformation programs. "
              "Stakeholder management, risk management, agile delivery and strategy. Lead teams, "
              "coordinate multiple vendors and report to leadership."),
]
