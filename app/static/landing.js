(() => {
    const body = document.body;
    const themeToggle = document.getElementById("themeToggle");
    const storedTheme = localStorage.getItem("pageindex-landing-theme");
    const prefersLight = window.matchMedia("(prefers-color-scheme: light)").matches;

    if (storedTheme === "light" || (!storedTheme && prefersLight)) {
        body.classList.add("light");
    }

    themeToggle?.addEventListener("click", () => {
        body.classList.toggle("light");
        localStorage.setItem("pageindex-landing-theme", body.classList.contains("light") ? "light" : "dark");
    });

    const reveals = document.querySelectorAll(".reveal");
    const observer = new IntersectionObserver((entries) => {
        for (const entry of entries) {
            if (entry.isIntersecting) {
                entry.target.classList.add("visible");
                observer.unobserve(entry.target);
            }
        }
    }, { threshold: 0.12 });

    reveals.forEach((el) => observer.observe(el));

    const canvas = document.getElementById("ragCanvas");
    if (!canvas || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        return;
    }

    const ctx = canvas.getContext("2d");
    const pointer = { x: 0, y: 0, active: false };
    let width = 0;
    let height = 0;
    let nodes = [];
    let animationId = 0;

    function resize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        width = canvas.offsetWidth;
        height = canvas.offsetHeight;
        canvas.width = Math.floor(width * dpr);
        canvas.height = Math.floor(height * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        const count = Math.max(42, Math.min(92, Math.floor(width * height / 16500)));
        nodes = Array.from({ length: count }, (_, index) => ({
            x: (index * 97) % width,
            y: (index * 53) % height,
            vx: ((index % 7) - 3) * 0.055,
            vy: (((index + 3) % 9) - 4) * 0.045,
            r: 1.4 + (index % 5) * 0.35,
        }));
    }

    function draw() {
        ctx.clearRect(0, 0, width, height);
        const isLight = body.classList.contains("light");
        const nodeColor = isLight ? "rgba(11, 115, 199, 0.5)" : "rgba(60, 183, 255, 0.55)";
        const linkColor = isLight ? "rgba(15, 148, 124, " : "rgba(49, 208, 170, ";

        for (const node of nodes) {
            node.x += node.vx;
            node.y += node.vy;

            if (node.x < -20) node.x = width + 20;
            if (node.x > width + 20) node.x = -20;
            if (node.y < -20) node.y = height + 20;
            if (node.y > height + 20) node.y = -20;

            if (pointer.active) {
                const dx = pointer.x - node.x;
                const dy = pointer.y - node.y;
                const dist = Math.hypot(dx, dy);
                if (dist < 160 && dist > 1) {
                    node.x -= dx * 0.0009;
                    node.y -= dy * 0.0009;
                }
            }
        }

        for (let i = 0; i < nodes.length; i++) {
            for (let j = i + 1; j < nodes.length; j++) {
                const a = nodes[i];
                const b = nodes[j];
                const dist = Math.hypot(a.x - b.x, a.y - b.y);
                if (dist < 150) {
                    const alpha = (1 - dist / 150) * 0.2;
                    ctx.strokeStyle = `${linkColor}${alpha})`;
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(a.x, a.y);
                    ctx.lineTo(b.x, b.y);
                    ctx.stroke();
                }
            }
        }

        for (const node of nodes) {
            ctx.fillStyle = nodeColor;
            ctx.beginPath();
            ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
            ctx.fill();
        }

        animationId = requestAnimationFrame(draw);
    }

    canvas.addEventListener("pointermove", (event) => {
        const rect = canvas.getBoundingClientRect();
        pointer.x = event.clientX - rect.left;
        pointer.y = event.clientY - rect.top;
        pointer.active = true;
    });

    canvas.addEventListener("pointerleave", () => {
        pointer.active = false;
    });

    window.addEventListener("resize", resize, { passive: true });
    resize();
    draw();

    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            cancelAnimationFrame(animationId);
        } else {
            draw();
        }
    });
})();
