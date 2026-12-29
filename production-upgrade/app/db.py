"""SQLite DB layer. Schema is Postgres-compatible in design (see docs/PRODUCTION_DB.md):
same tables/columns map to Postgres; chunks.embedding JSON -> pgvector vector(n)."""
import json, sqlite3, os
SCHEMA = """
CREATE TABLE IF NOT EXISTS roles(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, level INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, department TEXT NOT NULL,
  role_id INTEGER NOT NULL REFERENCES roles(id));
CREATE TABLE IF NOT EXISTS documents(
  id TEXT PRIMARY KEY, title TEXT NOT NULL, department TEXT NOT NULL,
  min_role_level INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS chunks(
  id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
  department TEXT NOT NULL, min_role_level INTEGER NOT NULL DEFAULT 1,
  text TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}', embedding TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS audit_logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL DEFAULT (datetime('now')),
  username TEXT NOT NULL, role TEXT NOT NULL, department TEXT NOT NULL,
  question TEXT NOT NULL, question_hash TEXT NOT NULL,
  retrieved_doc_ids TEXT NOT NULL DEFAULT '[]', outcome TEXT NOT NULL);
"""
ROLES = [("employee",1),("manager",2),("admin",3)]
USERS = [("hr_employee","hr","employee"),("hr_manager","hr","manager"),
         ("finance_employee","finance","employee"),("finance_manager","finance","manager"),
         ("admin","general","admin")]
# (doc_id,title,dept,min_level,text) synthetic demo corpus only
DOCS = [
 ("hr_leave","Leave Policy","hr",1,"Employees receive 24 days of annual leave each year. Sick leave is 10 days per year. Maternity leave is 26 weeks. Paternity leave is 15 days."),
 ("hr_remote","Remote Work","hr",1,"Hybrid policy requires 3 days per week in office. Internet allowance is 1500 rupees per month. Core hours are 10 am to 4 pm."),
 ("hr_benefits","Benefits","hr",1,"Health insurance coverage is 5 lakh rupees per employee. Gym reimbursement is 1000 rupees per month. Meal card benefit is 2200 rupees per month."),
 ("hr_onboarding","Onboarding","hr",1,"Probation period is 6 months. Notice period is 30 days. Every new joiner gets an onboarding buddy."),
 ("hr_manager_bands","Salary Bands Confidential","hr",2,"Manager confidential salary bands range from 8 to 14 lakh for band three. Increment budget for top performers is 12 percent. Succession plan names are reviewed quarterly by HR managers."),
 ("hr_manager_pip","PIP Manager Guide","hr",2,"Managers must document performance improvement plan milestones weekly. Calibration ratings for managers are finalised in March. Promotion shortlist criteria require two strong cycles."),
 ("fin_payroll","Payroll","finance",1,"Salary is credited on the last working day of each month. Provident fund contribution is 12 percent of basic salary. Payslips are available by the 1st of the month."),
 ("fin_travel","Travel Reimbursement","finance",1,"Travel claims must be submitted within 30 days. Hotel cap is 6000 rupees per night. Daily meal allowance during travel is 1500 rupees."),
 ("fin_tax","Tax Declarations","finance",1,"HRA exemption for metro cities is 50 percent of basic salary. Form 16 is issued by 15 June. Employees can change tax regime in April."),
 ("fin_procurement","Procurement","finance",1,"Laptops are refreshed every 3 years. Vendor onboarding requires KYC documents. Contract renewals need 60 days notice."),
 ("fin_manager_budget","Budget Confidential","finance",2,"Manager confidential department budget ceiling is 2 crore rupees. CFO approval threshold for managers is 10 lakh rupees. Vendor negotiation walk-away price is kept confidential by finance managers."),
 ("fin_manager_audit","Audit Manager Guide","finance",2,"Finance managers review audit findings every month. Write-off authority for managers is 50000 rupees. Treasury forecast variance above 5 percent needs manager escalation."),
 ("general_handbook","Company Handbook","general",1,"Office timings are 9 am to 6 pm. The company holiday list is published every January. Visitors must register at reception."),
]
def connect(path=":memory:"):
    c=sqlite3.connect(path); c.row_factory=sqlite3.Row; return c
def init_db(path=":memory:", embed=None):
    c=connect(path); c.executescript(SCHEMA)
    for n,l in ROLES: c.execute("INSERT OR IGNORE INTO roles(name,level) VALUES(?,?)",(n,l))
    for u,d,r in USERS:
        rid=c.execute("SELECT id FROM roles WHERE name=?",(r,)).fetchone()[0]
        c.execute("INSERT OR IGNORE INTO users(username,department,role_id) VALUES(?,?,?)",(u,d,rid))
    for doc_id,title,dept,lvl,text in DOCS:
        c.execute("INSERT OR REPLACE INTO documents VALUES(?,?,?,?)",(doc_id,title,dept,lvl))
        for i,sent in enumerate([s.strip() for s in text.split(".") if s.strip()]):
            emb=json.dumps(embed(sent)) if embed else "[]"
            c.execute("INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?)",
                      (f"{doc_id}#{i}",doc_id,dept,lvl,sent+".",json.dumps({"title":title}),emb))
    c.commit(); return c
def get_user(c,username):
    r=c.execute("""SELECT u.username,u.department,r.name role,r.level FROM users u
                   JOIN roles r ON r.id=u.role_id WHERE u.username=?""",(username,)).fetchone()
    return dict(r) if r else None
