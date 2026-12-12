import { CONFIG, powers } from './gameplay.mjs';

const { width, height } = CONFIG.canvas;
export const colors = {
	TRIANGLE: '#ff5576', CIRCLE: '#c789ff', SQUARE: '#ff994f',
	spread: '#ff76e1', rapid: '#ffe356', shield: '#44ffce', damage: '#ff405a'
};

// Each character is a pixel: body, highlight, or dark visor.
const sprites = {
	TRIANGLE: ['    2    ', '   212   ', '  21112  ', ' 1333331 ', '113222311', '111111111', '11 111 11', '1   1   1'],
	CIRCLE:   ['   222   ', '  21111  ', ' 2133311 ', '113323311', '211333112', ' 1111111 ', '  11 11  ', ' 1     1 '],
	SQUARE:   ['22     22', '112222211', '111111111', '133333331', '132232231', '111111111', ' 1 111 1 ', ' 11   11 '],
	ship:     ['    2    ', '   222   ', '   212   ', '  21112  ', '2 21312 2', '222131222', '221222122', '11 222 11', '1  1 1  1'],
	heart:    [' 11 11 ', '1111111', '1111111', ' 11111 ', '  111  ', '   1   '],
	spread:   ['   1   ', '1  1  1', '1  1  1', ' 1 1 1 ', ' 1 1 1 ', '  111  ', '   1   '],
	rapid:    ['   111 ', '  111  ', ' 111   ', '1111111', '   111 ', '  111  ', ' 111   '],
	shield:   ['  111  ', '1111111', '11   11', '11   11', ' 11 11 ', '  111  ', '   1   ']
};

export class CanvasRenderer {
	constructor(requestFrame) {
		this.canvas = document.createElement('canvas');
		this.canvas.width = width;
		this.canvas.height = height;
		this.ctx = this.canvas.getContext('2d', { alpha: false });
		this.ctx.textBaseline = 'middle';
		this.sky = this.ctx.createLinearGradient(0, 0, 0, height);
		this.sky.addColorStop(0, '#060a22');
		this.sky.addColorStop(0.68, '#160d39');
		this.sky.addColorStop(1, '#441654');
		this.stars = Array.from({ length: 75 }, () => ({
			x: Math.random() * width, y: Math.random() * height, size: 1 + Math.floor(Math.random() * 3)
		}));
		const font = new FontFace('Press Start 2P',
			'url(https://fonts.gstatic.com/s/pressstart2p/v15/e3t4euO8T-267oIAQAu6jDQyK3nVivNm4I81.woff2)');
		font.load().then(() => {
			document.fonts.add(font);
			requestFrame();
		}).catch(() => { /* Keep the monospace fallback when offline. */ });
	}

	text(label, x, y, size, color = 'white', align = 'center') {
		const ctx = this.ctx;
		ctx.font = `${size}px "Press Start 2P", monospace`;
		ctx.textAlign = align;
		ctx.fillStyle = color;
		ctx.fillText(label, x, y);
	}

	sprite(name, x, y, size, color) {
		const ctx = this.ctx;
		const rows = sprites[name];
		x = Math.round(x - rows[0].length * size / 2);
		y = Math.round(y - rows.length * size / 2);
		for (let j = 0; j < rows.length; j++) {
			for (let i = 0; i < rows[j].length; i++) {
				const pixel = rows[j][i];
				if (pixel === ' ') continue;
				ctx.fillStyle = pixel === '1' ? color : pixel === '2' ? '#faffff' : '#180f38';
				ctx.fillRect(x + i * size, y + j * size, size, size);
			}
		}
	}

	background(t) {
		const ctx = this.ctx;
		ctx.fillStyle = this.sky;
		ctx.fillRect(0, 0, width, height);
		for (const star of this.stars) {
			ctx.fillStyle = star.size === 3 ? '#9196d3' : '#484779';
			ctx.fillRect(star.x, (star.y + t * star.size * 9) % height, star.size, star.size);
		}
		ctx.strokeStyle = '#682b7b';
		ctx.beginPath();
		for (let i = -6; i <= 6; i++) {
			ctx.moveTo(214 + i * 36, 345);
			ctx.lineTo(214 + i * 85, height);
		}
		for (const y of [345, 354, 370, 395]) {
			ctx.moveTo(0, y);
			ctx.lineTo(width, y);
		}
		ctx.stroke();
	}

	title(s, t) {
		const lost = s.started;
		this.sprite('TRIANGLE', 108, 79, 4, colors.TRIANGLE);
		this.sprite('CIRCLE', 214, 67 + 5 * Math.sin(t * 3), 5, colors.CIRCLE);
		this.sprite('SQUARE', 320, 79, 4, colors.SQUARE);
		this.text(lost ? 'GAME OVER' : 'SHAD', 214, 144, 36, '#55f6ff');
		const line = lost ? `SCORE ${s.score}` : 'INVADERS';
		const size = Math.min(42, 366 / line.length);
		this.text(line, 214, 208, size, '#ad246d');
		this.text(line, 214, 201, size, '#ffda56');
		this.text(lost ? 'TAP TO RETRY' : 'TAP TO PLAY', 214, 292, 26, '#ffffff');
		this.text('ARROWS / STICK', 214, 356, 17, '#83faff');
		this.text('AUTO FIRE', 214, 389, 15);
	}

	hud(s) {
		const ctx = this.ctx;
		ctx.fillStyle = '#080c26';
		ctx.fillRect(0, 0, width, 44);
		this.text(String(s.score).padStart(5, '0'), 33, 27, 17, '#fff', 'left');
		this.text(s.waveTime < 1.45 ? s.shape : `WAVE ${s.wave}`, 214, 27, 17, colors[s.shape]);
		for (let i = 0; i < 3; i++) {
			this.sprite('heart', 330 + i * 28, 26, 3, i < s.health ? '#ff526c' : '#41395e');
		}
		for (const [i, type] of powers.entries()) {
			if (!s[type]) continue;
			const x = 24 + i * 135;
			this.sprite(type, x, 61, 2, colors[type]);
			this.text(type.toUpperCase(), x + 13, 60, 12, colors[type], 'left');
			ctx.fillStyle = colors[type];
			ctx.fillRect(x + 13, 70, type === 'shield' ? 75 : 75 * s[type] / CONFIG.gameplay.powerDuration, 3);
		}
		if (s.intermission) this.text('WAVE CLEAR', 214, 214, 25);
	}

	incoming(shot, t) {
		const ctx = this.ctx;
		const x = shot.x + 6;
		const y = shot.y + 6;
		ctx.save();
		ctx.strokeStyle = colors.damage;
		ctx.lineWidth = 3;
		ctx.fillStyle = colors.damage;
		if (shot.warning > 0) {
			ctx.setLineDash([5, 6]);
			ctx.beginPath();
			ctx.moveTo(x, y);
			ctx.lineTo(shot.target, CONFIG.ship.y);
			ctx.stroke();
			ctx.setLineDash([]);
			const radius = 16 + 3 * Math.sin(t * 20);
			ctx.strokeRect(x - radius, y - radius, radius * 2, radius * 2);
			this.text('!', shot.target, CONFIG.ship.y - 19, 20, '#ff7666');
		} else {
			ctx.translate(x, y);
			ctx.rotate(Math.PI / 4);
			ctx.fillRect(-8, -8, 16, 16);
			ctx.fillStyle = '#fff';
			ctx.fillRect(-4, -4, 8, 8);
		}
		ctx.restore();
	}

	play(s, t) {
		const ctx = this.ctx;
		const ship = s.ship;
		const x = ship.x + ship.width / 2;
		const y = ship.y + ship.height / 2;
		ctx.lineWidth = 1;
		for (const shot of ship.bullets) {
			ctx.fillStyle = shot.vx ? colors.spread : colors.rapid;
			ctx.fillRect(shot.x - 1, shot.y, shot.width + 2, shot.height + 5);
			ctx.fillStyle = 'white';
			ctx.fillRect(shot.x, shot.y, shot.width, shot.height);
		}
		for (const enemy of s.enemies) {
			const cx = enemy.x + enemy.width / 2;
			const cy = enemy.y + enemy.height / 2;
			ctx.fillStyle = colors[s.shape];
			ctx.fillRect(cx - 2, cy - 17, 4, 3 + 3 * Math.sin(t * 15 + cx));
			this.sprite(s.shape, cx, cy, 3, colors[s.shape]);
		}
		for (const drop of s.drops) {
			ctx.fillStyle = '#090c27';
			ctx.fillRect(drop.x - 2, drop.y - 3, 30, 32);
			ctx.lineWidth = 3;
			ctx.strokeStyle = colors[drop.type];
			ctx.strokeRect(drop.x - 2, drop.y - 3, 30, 32);
			this.sprite(drop.type, drop.x + 13, drop.y + 13, 3, colors[drop.type]);
		}
		if (s.incoming) this.incoming(s.incoming, t);
		ctx.fillStyle = '#51eaff';
		ctx.fillRect(x - 3, y + 12, 6, 9 + Math.sin(t * 42) * 4);
		if (s.shield) {
			ctx.beginPath();
			ctx.ellipse(x, y, 20, 26, 0, 0, Math.PI * 2);
			ctx.lineWidth = 3;
			ctx.strokeStyle = colors.shield;
			ctx.stroke();
		}
		ctx.globalAlpha = s.invulnerable && Math.sin(t * 35) < 0 ? 0.4 : 1;
		this.sprite('ship', x, y, 3, '#31dfff');
		ctx.globalAlpha = 1;
		this.hud(s);
	}

	render(s, effects, time) {
		this.background(time);
		if (s.started && s.is_alive) this.play(s, time);
		else this.title(s, time);
		effects.draw(this.ctx);
		this.ctx.fillStyle = '#06062416';
		for (let y = 0; y < height; y += 4) this.ctx.fillRect(0, y, width, 1);
	}
}
