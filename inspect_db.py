import sqlite3

DB = r"c:\Users\DELL\OneDrive\Desktop\New folder\chinook.db"

def main():
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name;")
    for typ, name, sql in cur.fetchall():
        print(f"-- {typ} {name} --")
        print(sql)
        print()
    conn.close()

if __name__ == '__main__':
    main()
