export const CONFIG = {
	canvas: { width: 428, height: 428 },
	ship: { x: 199, y: 376, width: 30, height: 27, speed: 245 },
	enemy: { width: 26, height: 26 },
	bullet: { width: 4, height: 14, speed: 475 },
	rendering: { maxPixels: 2500000, touchMaxPixels: 1500000, maxPixelRatio: 2 },
	gameplay: { autoShootInterval: 0.16, powerDuration: 4.5, joystickMaxRotation: Math.PI / 6 }
};

export const formations = ['TRIANGLE', 'CIRCLE', 'SQUARE'];
export const powers = ['spread', 'rapid', 'shield'];
const { width, height } = CONFIG.canvas;

function formationPoints(shape) {
	const points = [];
	// The cabinet stretches the square texture horizontally by about 1.4x.
	if (shape === 'TRIANGLE') {
		for (let row = 0; row < 6; row++) {
			for (let col = 0; col <= row; col++) {
				points.push([(col - row / 2) * 43, 95 + row * 36]);
			}
		}
	} else if (shape === 'CIRCLE') {
		for (let i = 0; i < 16; i++) {
			const angle = i * Math.PI / 8;
			points.push([76 * Math.cos(angle), 200 + 105 * Math.sin(angle)]);
		}
	} else {
		for (let row = 0; row < 5; row++) {
			for (let col = 0; col < 5; col++) {
				if (row === 0 || row === 4 || col === 0 || col === 4) {
					points.push([(col - 2) * 37, 95 + row * 51]);
				}
			}
		}
	}
	return points.sort((a, b) => a[1] - b[1]);
}

export class GameState {
	constructor() {
		this.initialized = false;
		this.reset();
	}

	reset() {
		this.started = false;
		this.is_alive = true;
		this.ship = { ...CONFIG.ship, bullets: [], movingLeft: false, movingRight: false };
		this.health = 3;
		this.score = 0;
		this.wave = 0;
		this.enemies = [];
		this.drops = [];
		this.incoming = null;
		this.spread = this.rapid = this.shield = 0;
		this.invulnerable = this.cooldown = this.intermission = 0;
	}

	restart() {
		this.reset();
		this.started = true;
		this.createEnemies();
	}

	createEnemies() {
		this.shape = formations[this.wave % formations.length];
		this.wave++;
		this.waveTime = this.kills = 0;
		this.fireDelay = 2.1;
		this.enemies = formationPoints(this.shape).map(([dx, y]) => ({
			...CONFIG.enemy, dx,
			x: width / 2 + dx - CONFIG.enemy.width / 2,
			y: y - CONFIG.enemy.height / 2
		}));
	}

	updateEnemies(dt) {
		this.waveTime += dt;
		const t = this.waveTime;
		const speed = Math.min(32, 12 + (this.wave - 1) * 2);
		// Swoop, weave, or march in steps while keeping the silhouette intact.
		const offset = this.shape === 'TRIANGLE' ? 41 * Math.sin(t * 1.3)
			: this.shape === 'CIRCLE' ? 60 * Math.sin(t * 0.95)
			: 55 * Math.tanh(3 * Math.sin(t * 1.2));
		for (const enemy of this.enemies) {
			enemy.x = width / 2 + enemy.dx + offset - enemy.width / 2;
			enemy.y += speed * dt;
		}
	}

	shoot() {
		for (const vx of this.spread ? [-138, 0, 138] : [0]) {
			this.ship.bullets.push({
				...CONFIG.bullet, vx,
				x: this.ship.x + (this.ship.width - CONFIG.bullet.width) / 2,
				y: this.ship.y
			});
		}
		this.cooldown += CONFIG.gameplay.autoShootInterval * (this.rapid ? 0.48 : 1);
	}
}

function overlaps(a, b) {
	return a.x < b.x + b.width && a.x + a.width > b.x &&
		a.y < b.y + b.height && a.y + a.height > b.y;
}

export class GameLogic {
	constructor(gameState, effectsManager) {
		this.gameState = gameState;
		this.effects = effectsManager;
	}

	update(dt) {
		const s = this.gameState;
		if (!s.started || !s.is_alive) return;
		// Keep fast shots from skipping over targets on slow frames.
		while (dt > 0 && s.is_alive) {
			const step = Math.min(dt, 1 / 60);
			this.step(step);
			dt -= step;
		}
	}

	step(dt) {
		const s = this.gameState;
		const ship = s.ship;
		const direction = Number(ship.movingRight) - Number(ship.movingLeft);
		ship.x = Math.max(0, Math.min(width - ship.width, ship.x + ship.speed * direction * dt));
		for (const timer of ['spread', 'rapid', 'invulnerable']) {
			s[timer] = Math.max(0, s[timer] - dt);
		}
		this.updateDrops(dt);
		if (s.intermission > 0) {
			s.intermission = Math.max(0, s.intermission - dt);
			if (!s.intermission) s.createEnemies();
			return;
		}
		s.updateEnemies(dt);
		// Let the player see the intact formation before auto-fire begins.
		if (s.waveTime < 0.7) return;
		s.cooldown -= dt;
		if (s.cooldown <= 0) {
			s.shoot();
			this.effects.fire();
		}
		this.updateShots(dt);
		this.checkBreaches();
		if (!s.is_alive) return;
		if (s.enemies.length) {
			this.updateIncoming(dt);
		} else {
			s.intermission = 1.15;
			ship.bullets.length = 0;
			s.incoming = null;
			s.cooldown = 0;
		}
	}

	updateShots(dt) {
		const s = this.gameState;
		const bullets = s.ship.bullets;
		for (let i = bullets.length - 1; i >= 0; i--) {
			const shot = bullets[i];
			shot.y -= shot.speed * dt;
			shot.x += shot.vx * dt;
			if (shot.y < -shot.height || shot.x < -shot.width || shot.x > width) {
				bullets.splice(i, 1);
				continue;
			}
			// Rows are ordered top to bottom, so resolve the nearest hit first.
			const index = s.enemies.findLastIndex(enemy => overlaps(shot, enemy));
			if (index < 0) continue;
			bullets.splice(i, 1);
			const [enemy] = s.enemies.splice(index, 1);
			const x = enemy.x + enemy.width / 2;
			const y = enemy.y + enemy.height / 2;
			s.score++;
			s.kills++;
			const big = s.kills === 9 || !s.enemies.length;
			this.effects.burst(x, y, s.shape, big);
			// Predictable early drops give every formation a chance to teach a power.
			if (s.kills === 2 || s.kills === 9) {
				const type = powers[((s.wave - 1) * 2 + (s.kills === 9 ? 1 : 0)) % powers.length];
				s.drops.push({ type, x: x - 13, y: y - 13, width: 26, height: 26 });
			}
		}
	}

	updateDrops(dt) {
		const s = this.gameState;
		for (let i = s.drops.length - 1; i >= 0; i--) {
			const drop = s.drops[i];
			drop.y += 105 * dt;
			if (overlaps(drop, s.ship)) {
				s[drop.type] = drop.type === 'shield' ? 1 : CONFIG.gameplay.powerDuration;
				this.effects.burst(drop.x + 13, drop.y + 13, drop.type, false);
				s.drops.splice(i, 1);
			} else if (drop.y > height) {
				s.drops.splice(i, 1);
			}
		}
	}

	updateIncoming(dt) {
		const s = this.gameState;
		if (!s.incoming) {
			s.fireDelay -= dt;
			if (s.fireDelay > 0) return;
			// Lock the target now. The player can dodge or shoot down the attacker.
			const source = s.enemies.findLast(enemy => enemy.y < s.ship.y - 60);
			if (!source) return;
			s.incoming = {
				source, warning: 0.65, target: s.ship.x + s.ship.width / 2,
				x: source.x + 7, y: source.y + 7, width: 12, height: 12
			};
			s.fireDelay = Math.max(0.65, 1.65 - s.wave * 0.1);
			return;
		}
		const shot = s.incoming;
		if (shot.warning > 0) {
			if (!s.enemies.includes(shot.source)) {
				s.incoming = null;
				return;
			}
			shot.x = shot.source.x + 7;
			shot.y = shot.source.y + 7;
			shot.warning -= dt;
			if (shot.warning > 0) return;
			const travel = Math.max(0.45, (s.ship.y - shot.y) / 220);
			shot.vx = (shot.target - shot.x - 6) / travel;
			shot.vy = (s.ship.y + 8 - shot.y) / travel;
			return;
		}
		shot.x += shot.vx * dt;
		shot.y += shot.vy * dt;
		if (overlaps(shot, s.ship)) {
			this.damage(shot.x + 6);
			s.incoming = null;
		} else if (shot.y > height) {
			s.incoming = null;
		}
	}

	checkBreaches() {
		const s = this.gameState;
		for (let i = s.enemies.length - 1; i >= 0; i--) {
			const enemy = s.enemies[i];
			if (enemy.y + enemy.height < s.ship.y + s.ship.height && !overlaps(s.ship, enemy)) continue;
			s.enemies.splice(i, 1);
			this.damage(enemy.x + enemy.width / 2);
			if (!s.is_alive) return;
		}
	}

	damage(x) {
		const s = this.gameState;
		// A whole row crossing together costs at most one life.
		if (s.invulnerable) return;
		s.invulnerable = 1;
		const blocked = s.shield > 0;
		if (blocked) s.shield = 0;
		else s.health--;
		this.effects.burst(x, s.ship.y, blocked ? 'shield' : 'damage', !blocked);
		if (!s.health) {
			s.is_alive = false;
			this.effects.gameOver(s.score);
		}
	}
}
