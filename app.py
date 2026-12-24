"""Olimpo Recovery — GUI local, Windows/Linux."""
import os
import queue
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from engine import Settings, VERSION, collect, run, suitable

BG = '#f0f4fa'
INK = '#142942'
BLUE = '#176ba0'


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Olimpo Recovery • GESD')
        self.geometry('940x640')
        self.minsize(760, 460)
        self.configure(bg=BG)
        self.files = []
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        self.last = None
        self.dest = tk.StringVar()
        self.width = tk.StringVar(value='1242')
        self.channels = tk.StringVar(value='3')
        self.quality = tk.StringVar(value='0')
        self.ffmpeg = tk.StringVar()
        self.faad = tk.StringVar()
        self.untrunc = tk.StringVar()
        self.max_mib = tk.StringVar(value='256')
        self.reference_dir = tk.StringVar()
        self.backup_dir = tk.StringVar()
        self.source_roots = set()
        self.resume_dir = tk.StringVar()
        self.status = tk.StringVar(value='Selecciona los archivos .gesd que quieras recuperar.')
        self.num = tk.StringVar(value='0 archivos')
        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        self.style.configure('TFrame', background=BG)
        self.style.configure('TLabel', background=BG, foreground=INK, font=('Segoe UI', 10))
        self.style.configure('TButton', font=('Segoe UI', 10), padding=7)
        self.style.configure('Primary.TButton', background=BLUE, foreground='white', font=('Segoe UI', 11, 'bold'), padding=10)
        self.style.map('Primary.TButton', background=[('disabled', '#a3b7c8'), ('active', '#125782')])
        self.style.configure('Treeview', rowheight=28, font=('Segoe UI', 10))
        self.style.configure('Treeview.Heading', font=('Segoe UI', 10, 'bold'))
        header = tk.Frame(self, bg=INK)
        header.pack(fill='x')
        tk.Label(header, text='OLIMPO  /  RECOVERY', font=('Segoe UI', 21, 'bold'), fg='white', bg=INK).pack(anchor='w', padx=20, pady=(8, 0))
        tk.Label(header, text=f'Recuperación local de archivos GESD  •  Versión experimental {VERSION}', font=('Segoe UI', 10), fg='#afc9e2', bg=INK).pack(anchor='w', padx=21, pady=(1, 8))
        body = ttk.Frame(self, padding=(16, 8))
        body.pack(fill='both', expand=True)
        top = ttk.Frame(body)
        top.pack(fill='x', pady=(0, 8))
        ttk.Label(top, text='1. Archivos cifrados', font=('Segoe UI', 12, 'bold')).pack(side='left')
        ttk.Label(top, textvariable=self.num).pack(side='right')
        bar = ttk.Frame(body)
        bar.pack(fill='x', pady=(0, 7))
        self.controls = []
        for label, cmd in [
            ('Agregar archivos', self.add_files),
            ('Agregar carpeta', self.add_folder),
            ('Quitar seleccionados', self.remove),
            ('Vaciar lista', self.clear),
        ]:
            b = ttk.Button(bar, text=label, command=cmd)
            b.pack(side='left', padx=(0, 6))
            self.controls.append(b)
        ttk.Label(body, text='2. Carpeta de destino', font=('Segoe UI', 12, 'bold')).pack(anchor='w', pady=(5, 4))
        dest = ttk.Frame(body)
        dest.pack(fill='x')
        e = ttk.Entry(dest, textvariable=self.dest)
        e.pack(side='left', fill='x', expand=True)
        self.controls.append(e)
        b = ttk.Button(dest, text='Examinar…', command=self.choose_dest)
        b.pack(side='left', padx=(8, 0))
        self.controls.append(b)
        opt = ttk.Frame(body)
        opt.pack(fill='x', pady=(6, 4))
        ttk.Label(opt, text='PNG, JPG/JPEG, M4A y MP4  ·  Perfiles limitados; no descifra claves.').pack(side='left')
        b = ttk.Button(opt, text='Opciones y dependencias', command=self.options)
        b.pack(side='right')
        self.controls.append(b)
        actions = ttk.Frame(body)
        actions.pack(fill='x', pady=(3, 8))
        self.start = ttk.Button(actions, text='▶ INICIAR RECUPERACIÓN', style='Primary.TButton', command=self.begin)
        self.start.pack(side='left', fill='x', expand=True)
        self.cancel = ttk.Button(actions, text='Detener', command=self.stop.set, state='disabled')
        self.cancel.pack(side='left', padx=6)
        self.open = ttk.Button(actions, text='Abrir resultados', command=self.open_results, state='disabled')
        self.open.pack(side='right')
        self.progress = ttk.Progressbar(body, mode='determinate')
        self.progress.pack(fill='x', pady=(0, 6))
        ttk.Label(body, textvariable=self.status, wraplength=830).pack(anchor='w')
        area = ttk.Frame(body)
        area.pack(fill='both', expand=True, pady=(8, 0))
        self.tree = ttk.Treeview(area, columns=('file', 'state', 'detail'), show='headings', selectmode='extended', height=3)
        for n, label, w in [('file', 'Archivo', 365), ('state', 'Estado', 165), ('detail', 'Resultado', 315)]:
            self.tree.heading(n, text=label)
            self.tree.column(n, width=w, stretch=n != 'state')
        scroll = ttk.Scrollbar(area, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.after(80, self.poll)

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for i, p in enumerate(self.files):
            self.tree.insert('', 'end', iid=str(i), values=(p.name, 'Pendiente', str(p.parent)))
        self.num.set(f'{len(self.files)} archivos')

    def append(self, items):
        self.files = list(dict.fromkeys(self.files + [Path(p).resolve() for p in items if suitable(Path(p))]))
        self.refresh()

    def add_files(self):
        self.append(filedialog.askopenfilenames(title='Seleccionar copias GESD', filetypes=[('Archivos GESD', '*.gesd'), ('Todos', '*')]))

    def add_folder(self):
        d = filedialog.askdirectory(title='Carpeta con copias GESD')
        if d:
            self.source_roots.add(Path(d).resolve())
            self.append(collect(d))

    def remove(self):
        ii = {int(i) for i in self.tree.selection()}
        self.files = [p for i, p in enumerate(self.files) if i not in ii]
        self.refresh()

    def clear(self):
        self.files = []
        self.source_roots.clear()
        self.refresh()

    def choose_dest(self):
        d = filedialog.askdirectory(title='Carpeta de resultados')
        if d:
            self.dest.set(d)

    def options(self):
        w = tk.Toplevel(self)
        w.title('Opciones')
        w.geometry('820x560')
        w.transient(self)
        w.grab_set()
        f = ttk.Frame(w, padding=16)
        f.pack(fill='both', expand=True)
        rows = [
            ('Ancho PNG supuesto', self.width, ''),
            ('Canales PNG (3 o 4)', self.channels, ''),
            ('Calidad JPEG (0=automática, 1–100 manual)', self.quality, ''),
            ('FFmpeg (ejecutable)', self.ffmpeg, 'file'),
            ('FAAD2 (DLL, opcional para MP4 con audio)', self.faad, 'file'),
            ('untrunc (ejecutable externo opcional, MP4)', self.untrunc, 'file'),
            ('Límite por archivo (MiB)', self.max_mib, ''),
            ('Carpeta de JPG/MP4 sanos (opcional)', self.reference_dir, 'dir'),
            ('Buscar copias sanas en respaldos/ZIP (opcional)', self.backup_dir, 'dir'),
            ('Reanudar lote previo (carpeta Olimpo_Recovery_*)', self.resume_dir, 'dir'),
        ]
        for i, (label, var, kind) in enumerate(rows):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky='w', pady=4)
            ttk.Entry(f, textvariable=var, width=34).grid(row=i, column=1, sticky='ew', padx=6)
            if kind:
                def choose(v=var, k=kind):
                    p = filedialog.askdirectory(parent=w) if k == 'dir' else filedialog.askopenfilename(parent=w)
                    if p:
                        v.set(p)
                ttk.Button(f, text='…', command=choose).grid(row=i, column=2)
        f.columnconfigure(1, weight=1)
        ttk.Label(
            f,
            text='PNG y JPEG están integrados. M4A/MP4 requieren FFmpeg; FAAD2 y untrunc son opcionales y externos. Los originales nunca se modifican.',
            wraplength=650,
        ).grid(row=len(rows), column=0, columnspan=3, sticky='w', pady=10)
        ttk.Button(f, text='Aceptar', command=w.destroy).grid(row=len(rows) + 1, column=2)

    def begin(self):
        if self.busy:
            return
        try:
            resume = self.resume_dir.get().strip() or None
            if not self.files:
                raise ValueError('Selecciona al menos un archivo .gesd.')
            if not resume and (not self.dest.get().strip() or not Path(self.dest.get()).is_dir()):
                raise ValueError('Selecciona una carpeta de destino válida.')
            if resume and not Path(resume).is_dir():
                raise ValueError('La carpeta de lote a reanudar no existe.')
            s = Settings(
                width=int(self.width.get()),
                channels=int(self.channels.get()),
                jpeg_quality=int(self.quality.get()),
                ffmpeg=self.ffmpeg.get().strip(),
                faad=self.faad.get().strip(),
                untrunc=self.untrunc.get().strip(),
                max_mib=int(self.max_mib.get()),
                reference_dir=self.reference_dir.get().strip(),
                backup_dir=self.backup_dir.get().strip(),
            )
            if s.backup_dir and not Path(s.backup_dir).is_dir():
                raise ValueError('Carpeta de respaldos inexistente.')
            if s.reference_dir and not Path(s.reference_dir).is_dir():
                raise ValueError('Carpeta de referencia inexistente.')
            if not 1 <= s.width <= 10000 or s.channels not in (3, 4) or not 0 <= s.jpeg_quality <= 100 or not 1 <= s.max_mib <= 1024:
                raise ValueError('Opciones inválidas.')
        except ValueError as e:
            messagebox.showerror('Revisa los datos', str(e))
            return
        self.stop.clear()
        self.busy = True
        self.refresh()
        self.start.configure(state='disabled')
        self.cancel.configure(state='normal')
        self.open.configure(state='disabled')
        for b in self.controls:
            b.configure(state='disabled')
        self.progress.configure(maximum=len(self.files), value=0)
        files = list(self.files)
        dest = self.dest.get()

        def worker():
            try:
                self.events.put(('done', run(files, dest, s, lambda *a: self.events.put(('step', a)), self.stop.is_set, resume_dir=resume, source_roots=tuple(self.source_roots))))
            except Exception as e:
                self.events.put(('error', str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == 'step':
                    i, total, name, r = payload
                    self.progress.configure(value=i)
                    self.status.set(f'{i}/{total}  ·  {name}')
                    if r:
                        state_label = {
                            'RECUPERACION_PARCIAL': 'Recuperación parcial',
                            'RECUPERACION_PARCIAL_SOLO_AUDIO': 'Solo audio (parcial)',
                            'RESPALDO_COINCIDENTE': 'Respaldo coincidente',
                            'CLAVE_REQUERIDA': 'Clave requerida',
                        }.get(r['estado'], 'No recuperado')
                        self.tree.item(str(i - 1), values=(name, state_label, r.get('salida', r.get('motivo', ''))))
                    else:
                        self.tree.item(str(i), values=(name, 'Analizando…', ''))
                else:
                    self.busy = False
                    self.start.configure(state='normal')
                    self.cancel.configure(state='disabled')
                    for b in self.controls:
                        b.configure(state='normal')
                    if kind == 'done':
                        self.last, rows = payload
                        ok = sum(r['estado'] in ('RECUPERACION_PARCIAL', 'RECUPERACION_PARCIAL_SOLO_AUDIO') for r in rows)
                        copias = sum(r['estado']=='RESPALDO_COINCIDENTE' for r in rows)
                        self.status.set(f'{ok}/{len(rows)} parciales; {copias} respaldos coincidentes. Originales preservados. Resultados: {self.last}')
                        self.open.configure(state='normal')
                    else:
                        messagebox.showerror('Error', payload)
                        self.status.set(payload)
        except queue.Empty:
            pass
        self.after(80, self.poll)

    def open_results(self):
        if self.last and os.name == 'nt':
            os.startfile(str(self.last))
        elif self.last:
            messagebox.showinfo('Resultados', str(self.last))

    def close(self):
        if self.busy:
            messagebox.showinfo('Proceso activo', 'Detén el proceso y espera a que termine el archivo actual.')
            return
        self.destroy()


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        import importlib.util
        from io import BytesIO
        from PIL import Image
        if getattr(sys, 'frozen', False):
            for module in ('PIL.ImageMath', 'PIL._imagingmath'):
                assert importlib.util.find_spec(module) is None, f'Unexpected vulnerable component: {module}'
        for fmt in ('JPEG', 'PNG'):
            image = BytesIO()
            Image.new('RGB', (32, 32), (66, 99, 120)).save(image, fmt)
            image.seek(0)
            with Image.open(image, formats=[fmt]) as decoded:
                decoded.load()
                assert decoded.size == (32, 32) and decoded.format == fmt
        root = App()
        root.update()
        assert root.tree['columns'] == ('file', 'state', 'detail')
        assert root.winfo_exists()
        for width, height in [(940, 640), (900, 500), (1366, 690)]:
            root.geometry(f'{width}x{height}')
            root.update_idletasks()
            root.update()
            assert root.start.winfo_ismapped(), f'Recovery button hidden at {width}x{height}'
            assert root.start.winfo_height() > 10
            assert root.start.winfo_rooty() + root.start.winfo_height() <= root.winfo_rooty() + root.winfo_height(), 'Recovery button clipped'
            assert root.start.winfo_rootx() >= root.winfo_rootx()
            assert root.tree.winfo_rooty() >= root.start.winfo_rooty() + root.start.winfo_height(), 'Tree overlaps action'
        root.destroy()
    else:
        App().mainloop()

