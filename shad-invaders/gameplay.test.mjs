import test from 'node:test';
import assert from 'node:assert/strict';
import { CONFIG, GameLogic, GameState } from './gameplay.mjs';

function start() {
	const state = new GameState();
	const scores = [];
	const bursts = [];
	const logic = new GameLogic(state, {
		fire() {},
		burst: (...args) => bursts.push(args),
		gameOver: score => scores.push(score)
	});
	state.restart();
	return { state, logic, scores, bursts };
}

test('waves cycle through intact formations with a break and no leftover shots', () => {
	const { state, logic } = start();
	for (const [shape, count] of [['TRIANGLE', 21], ['CIRCLE', 16], ['SQUARE', 16], ['TRIANGLE', 21]]) {
		assert.equal(state.shape, shape);
		assert.equal(state.enemies.length, count);
		const points = new Set(state.enemies.map(e => `${e.x},${e.y}`));
		assert.equal(points.size, count);
		state.enemies.length = 0;
		logic.update(0.8);
		assert.ok(state.intermission > 0);
		assert.equal(state.ship.bullets.length, 0);
		logic.update(1.1);
	}
});

test('kills drop powers, with big bursts only on the milestone and final hit', () => {
	const { state, logic, bursts } = start();
	while (state.enemies.length) {
		const { x, y } = state.enemies.at(-1);
		state.ship.bullets.push({ ...CONFIG.bullet, x, y, vx: 0 });
		logic.updateShots(0.01);
	}
	assert.equal(state.score, 21);
	assert.deepEqual(state.drops.map(d => d.type), ['spread', 'rapid']);
	assert.equal(bursts.filter(([, , , big]) => big).length, 2);
});

test('collected powers stack, expire on the clock, and shield absorbs one breach', () => {
	const { state, logic } = start();
	state.drops = ['spread', 'rapid', 'shield'].map(type => ({
		type, x: state.ship.x, y: state.ship.y, width: 26, height: 26
	}));
	logic.update(0.01);
	assert.equal(state.drops.length, 0);
	state.shoot();
	assert.equal(state.ship.bullets.length, 3);
	assert.ok(state.cooldown < CONFIG.gameplay.autoShootInterval);
	state.enemies.forEach(e => { e.y = 410; });
	logic.checkBreaches();
	assert.equal(state.shield, 0);
	assert.equal(state.health, 3);
	state.intermission = 10;
	logic.update(CONFIG.gameplay.powerDuration + 0.1);
	assert.equal(state.spread, 0);
	assert.equal(state.rapid, 0);
});

test('enemy warning locks a dodgeable target and can be interrupted', () => {
	for (const action of ['stay', 'move', 'interrupt']) {
		const { state, logic } = start();
		state.fireDelay = 0;
		logic.updateIncoming(0.01);
		assert.ok(state.incoming.warning > 0);
		if (action === 'move') state.ship.x = 0;
		if (action === 'interrupt') state.enemies.splice(state.enemies.indexOf(state.incoming.source), 1);
		for (let i = 0; i < 180 && state.incoming; i++) logic.updateIncoming(1 / 60);
		assert.equal(state.health, action === 'stay' ? 2 : 3);
		assert.equal(state.incoming, null);
	}
});

test('simultaneous breaches cost one life, game over submits once, restart clears state', () => {
	const { state, logic, scores } = start();
	state.enemies.forEach(e => { e.y = 410; });
	logic.checkBreaches();
	assert.equal(state.health, 2);
	logic.update(90);
	logic.update(1);
	assert.equal(state.is_alive, false);
	assert.deepEqual(scores, [state.score]);
	state.restart();
	assert.deepEqual(state, start().state);
});
